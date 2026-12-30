# Copyright (c) 2022-2023 Mitsubishi Electric Research Laboratories (MERL)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import math

import torch

from pixpnet.data import SubsetWithIdx
from pixpnet.protonets.models.protonet import compute_distances
from pixpnet.utils import get_logger
from pixpnet.utils_torch import unravel_index

logger = get_logger(__name__)

def normalized_projection_gaps(protonet, fmap_patches):
    """
    Normalized distance between each prototype and its selected latent patch.
    Range: [0, 1]. 0 means prototype and patch coincide. Lower is better.
    """
    prototypes = protonet.prototype_vectors.detach().flatten(start_dim=1)
    patches = fmap_patches.detach().flatten(start_dim=1)

    numerator = torch.linalg.vector_norm(prototypes - patches, ord=2, dim=1)

    denominator = (
        torch.linalg.vector_norm(prototypes, ord=2, dim=1)
        + torch.linalg.vector_norm(patches, ord=2, dim=1)
        + torch.finfo(prototypes.dtype).eps
    )

    gaps = numerator / denominator

    # Numerical safeguard for floating-point roundoff.
    return gaps.clamp(min=0.0, max=1.0)


def push_prototypes(
    dataloader: SubsetWithIdx, protonet, class_specific=True, preprocess_func=None, duplicate_filter="sample",
    alpha=0.0, beta=0.0, top_k=5, global_prototypes=None,
):
    """Push prototypes onto real training patches using the standard or calibrated objective."""
    if not all(math.isfinite(weight) and weight >= 0 for weight in (alpha, beta)):
        raise ValueError("Push weights must be finite and nonnegative.")

    alpha_eff = alpha if global_prototypes is not None else 0.0
    calibrated = alpha_eff > 0 or beta > 0
    if calibrated and protonet.distance != "l2":
        raise ValueError("Calibrated push requires squared L2 distance.")
    if beta > 0 and (top_k < 2 or duplicate_filter not in {"sample", "none", None}):
        raise ValueError("Representative push requires K >= 2 and duplicate_filter='sample' or 'none'.")
    if alpha_eff > 0:
        if global_prototypes.shape != protonet.prototype_vectors.shape:
            raise ValueError("Global and local prototype shapes must match.")
        global_prototypes = global_prototypes.detach().to(protonet.prototype_vectors)

    was_training = protonet.training
    protonet.eval()

    prototype_shape = protonet.prototype_shape
    n_prototypes = protonet.num_prototypes
    prototype_layer_stride = protonet.prototype_layer_stride

    device = protonet.prototype_vectors.device
    dtype = protonet.prototype_vectors.dtype

    # saves the closest distance seen so far
    min_proto_dists = torch.full((n_prototypes,), torch.inf, dtype=dtype, device=device)
    # saves the patch representation that gives the current smallest distance
    min_fmap_patches = torch.zeros(prototype_shape, dtype=dtype, device=device)
    # saves the sample indices that each prototype corresponds to in dataloader
    min_sample_idxs = protonet.corresponding_sample_idxs
    # save the feature map indices
    min_fmap_idxs = protonet.min_fmap_idxs

    # In calibrated mode keep a separate result for the exact original push, for n_changed.
    # The standard path keeps its original tensors and update rules.
    if calibrated:
        min_sample_idxs = min_sample_idxs.clone()
        min_fmap_idxs = min_fmap_idxs.clone()
    standard = (min_proto_dists, min_fmap_patches, min_sample_idxs, min_fmap_idxs)
    selected = tuple(t.clone() for t in standard) if calibrated else standard
    candidates = [[] for _ in range(n_prototypes)] if beta > 0 else None
    seen_samples = set()

    try:
        with torch.no_grad():
            for sample_idxs, x, y in dataloader:
                x, y = x.to(device), y.to(device)
                batch_output = None

                if calibrated:
                    # Reuse a single forward pass for the calibrated and original assignments.
                    features, local_dists = protonet.push_forward(preprocess_func(x) if preprocess_func is not None else x)
                    batch_output = (features, local_dists)

                    if beta > 0:
                        ids = sample_idxs.tolist()
                        if len(set(ids)) != len(ids) or seen_samples.intersection(ids):
                            raise ValueError("Representative push requires each original image to occur only once.")
                        seen_samples.update(ids)
                        _collect_topk_candidates(sample_idxs, y, features, local_dists, protonet,
                                                 candidates, top_k, class_specific)
                    else:
                        scores = local_dists + alpha_eff * compute_distances("l2", features, global_prototypes, protonet.ones)
                        _update_prototypes_on_batch(
                            sample_idxs, x, y, protonet, *selected, class_specific, None,
                            prototype_layer_stride, duplicate_filter, batch_output=(features, scores),
                        )

                # Exact original push, on unmodified local distance maps and with the original sample filter.
                _update_prototypes_on_batch(
                    sample_idxs, x, y, protonet, *standard, class_specific, preprocess_func,
                    prototype_layer_stride, duplicate_filter, batch_output=batch_output,
                )

            mean_repr = None
            if beta > 0:
                mean_repr = _select_consensus_prototypes(candidates, alpha_eff, beta, global_prototypes,
                                                         duplicate_filter, *selected)

            if calibrated:
                if not torch.isfinite(standard[0]).all() or not torch.isfinite(selected[0]).all():
                    raise RuntimeError("Standard or calibrated push could not assign a valid patch to every prototype.")
                _, min_fmap_patches, min_sample_idxs, min_fmap_idxs = selected
                changed = (min_sample_idxs != standard[2]) | (min_fmap_idxs != standard[3]).any(dim=1)
                n_changed = int(changed.sum())

                # Keep the original distance logs meaningful: report D_local rather than J.
                min_proto_dists = (min_fmap_patches - protonet.prototype_vectors).flatten(1).square().sum(dim=1)
            else:
                n_changed = 0

            if alpha > 0 or beta > 0:
                msg = f"Calibrated push: alpha_eff={alpha_eff:g}, beta={beta:g}, n_changed={n_changed}/{n_prototypes}"
                if alpha_eff > 0:
                    mean_global = (min_fmap_patches - global_prototypes).flatten(1).square().sum(dim=1).mean().item()
                    msg += f", mean_D_global={mean_global:.6f}"
                if beta > 0:
                    msg += f", K={top_k}, mean_R={mean_repr:.6f}"
                logger.info(msg)

            q = torch.tensor([0, 0.25, 0.50, 0.75, 1], dtype=dtype, device=device)
            dist_percentiles = torch.quantile(min_proto_dists, q).tolist()
            logger.info(
                f"Prototypes pushing distances stats:\n"
                f'    {" / ".join(f"{x * 100:6.2f}%" for x in q.tolist())}\n'
                f'    {" / ".join(f"{x:7.4f}" for x in dist_percentiles)}\n'
                f"    {int(torch.isnan(min_proto_dists).sum())} / "
                f"{min_proto_dists.numel()} are NaN"
            )

            # Executing push...
            prototype_update = torch.reshape(min_fmap_patches, prototype_shape)

            proto_norm_pre = torch.norm(protonet.prototype_vectors)
            proto_norm_post = torch.norm(prototype_update)

            logger.info(
                f"Prototype vector Frobenius norm pre- and post-push: " f"{proto_norm_pre:.4f} --> {proto_norm_post:.4f}"
            )

            # Save the distance prototype-patch selected by the push before replacement.
            # Plain tensor attribute: it is intentionally not part of state_dict.
            protonet._last_pre_push_projection_gaps = (
                normalized_projection_gaps(protonet, min_fmap_patches).detach().cpu().clone()
            )

            protonet.set_prototypes(
                prototype_update,  # P x D x K x K
                corresponding_sample_idxs=min_sample_idxs,  # P
                min_fmap_idxs=min_fmap_idxs,  # P x 4
            )
    finally:
        if was_training:
            protonet.train()


def _update_prototypes_on_batch(
    sample_idxs,
    x,
    y,  # required if class_specific
    protonet,
    min_proto_dists,  # this will be updated
    min_fmap_patches,  # this will be updated
    min_sample_idxs,
    min_fmap_idxs,
    class_specific,
    preprocess_func,
    proto_layer_stride,
    duplicate_filter,
    batch_output=None,
):
    """update each prototype for current search batch"""
    if duplicate_filter == "none":
        duplicate_filter = None

    if batch_output is None:
        if preprocess_func is not None:
            x = preprocess_func(x)
        features, proto_dists = protonet.push_forward(x)
    else:
        features, proto_dists = batch_output

    if class_specific:
        # Set dists of non-target prototypes to inf to prevent pushing
        #  non-class-specific prototypes
        prototype_classes = protonet.prototype_class_identity.argmax(dim=1)
        proto_dists[y[:, None] != prototype_classes[None]] = torch.inf

    n_prototypes, proto_dim, proto_h, proto_w = protonet.prototype_shape

    for j in range(n_prototypes):
        if duplicate_filter:
            # iterate by minimum distance to determine prototype. same prototype
            #  is avoided by setting all prototype distances to inf. we need to
            #  go by global minimum distance to determine which patch/sample
            #  should be assigned to which image, otherwise we can end up with
            #  non-min-dist pushing if iterating arbitrarily.
            min_proto_dist_idx = torch.argmin(proto_dists)
            min_proto_dist_idx = unravel_index(min_proto_dist_idx, proto_dists.size())
            min_proto_dist_j = proto_dists[min_proto_dist_idx].clone()
            # adjust j (the prototype idx) and grab sample/patch idxs
            idx, j, patch_idx_h, patch_idx_w = min_proto_dist_idx
            # mark all dists for prototype j off-limits from here-on-out (every
            #  other value is higher, so if the patch is not selected then
            #  nothing else possibly could be)
            proto_dists[:, j, :, :] = torch.inf
        else:
            # iterate prototype by prototype as we are not preventing duplicate
            #  prototypes
            proto_dist_j = proto_dists[:, j, :, :]
            min_proto_dist_j_idx = torch.argmin(proto_dist_j)
            idx, patch_idx_h, patch_idx_w = unravel_index(min_proto_dist_j_idx, proto_dist_j.size())
            min_proto_dist_j = proto_dist_j[idx, patch_idx_h, patch_idx_w]

        if min_proto_dist_j < min_proto_dists[j]:
            # retrieve the corresponding feature map patch
            fmap_h_start = patch_idx_h * proto_layer_stride
            fmap_h_end = fmap_h_start + proto_h
            fmap_w_start = patch_idx_w * proto_layer_stride
            fmap_w_end = fmap_w_start + proto_w
            # @formatter:off
            min_fmap_patch_j = features[idx, :, fmap_h_start:fmap_h_end, fmap_w_start:fmap_w_end]
            # @formatter:on

            # store the patch and its distance from prototype j
            min_proto_dists[j] = min_proto_dist_j
            min_fmap_patches[j] = min_fmap_patch_j
            min_sample_idxs[j] = sample_idxs[idx]
            min_fmap_idxs[j] = torch.tensor(
                [fmap_h_start, fmap_h_end, fmap_w_start, fmap_w_end],
                dtype=min_fmap_idxs.dtype,
                device=min_fmap_idxs.device,
            )

            # proto_dists: N x P x H x W
            if duplicate_filter:
                if duplicate_filter == "sample":
                    # mark all dists for sample off-limits
                    proto_dists[idx] = torch.inf
                elif duplicate_filter == "patch":
                    # mark all dists for sample patch off-limits
                    proto_dists[idx, :, patch_idx_h, patch_idx_w] = torch.inf
                else:
                    raise NotImplementedError(f"duplicate_filter = {duplicate_filter}")


def _collect_topk_candidates(sample_idxs, y, features, local_dists, protonet, candidates, top_k, class_specific):
    """Collect K nearest patches per prototype, at most one patch per image."""
    if class_specific:
        classes = protonet.prototype_class_identity.argmax(dim=1)
        local_dists = local_dists.masked_fill((y[:, None] != classes[None])[:, :, None, None], torch.inf)

    image_dists, patch_idxs = local_dists.flatten(2).min(dim=2)
    image_dists, patch_idxs = image_dists.cpu(), patch_idxs.cpu()
    stride = protonet.prototype_layer_stride
    _, _, proto_h, proto_w = protonet.prototype_shape
    dist_w = local_dists.shape[-1]

    for j, pool in enumerate(candidates):
        for idx in image_dists[:, j].argsort(stable=True)[:top_k].tolist():
            dist = image_dists[idx, j].item()
            if not math.isfinite(dist):
                continue
            h, w = divmod(patch_idxs[idx, j].item(), dist_w)
            h, w = h * stride, w * stride
            coords = (h, h + proto_h, w, w + proto_w)
            patch = features[idx, :, h:h + proto_h, w:w + proto_w].clone()
            pool.append((dist, int(sample_idxs[idx]), coords, patch))

        # Merge the candidates from this batch with the previous Top-K.
        pool.sort(key=lambda c: c[0])
        del pool[top_k:]


def _select_consensus_prototypes(candidates, alpha, beta, global_prototypes, duplicate_filter,
                                 min_scores, min_fmap_patches, min_sample_idxs, min_fmap_idxs):
    """Evaluate J on fixed Top-K sets, then greedily assign distinct source images."""
    edges = []
    for j, pool in enumerate(candidates):
        if not pool:
            raise RuntimeError(f"No valid push candidates for prototype {j}.")
        patches = torch.stack([c[3] for c in pool]).flatten(1)
        local_dists = patches.new_tensor([c[0] for c in pool])
        k = len(pool)
        # The mean includes all other original candidates, even if later blocked by the sample filter.
        repr_cost = (patches[:, None] - patches[None, :]).square().sum(dim=-1).sum(dim=1) / max(k - 1, 1)
        scores = local_dists + beta * repr_cost
        if alpha > 0:
            scores = scores + alpha * (patches - global_prototypes[j].flatten()).square().sum(dim=1)
        edges.extend((score, j, idx, r) for idx, (score, r) in enumerate(zip(scores.tolist(), repr_cost.tolist())))

    used_images, assigned = set(), set()
    selected_repr = []
    for score, j, idx, r in sorted(edges):
        if not math.isfinite(score):
            raise RuntimeError("Non-finite consensus push score.")
        _, sample_idx, coords, patch = candidates[j][idx]
        if j in assigned or (duplicate_filter == "sample" and sample_idx in used_images):
            continue
        min_scores[j] = score
        min_fmap_patches[j] = patch
        min_sample_idxs[j] = sample_idx
        min_fmap_idxs[j] = min_fmap_idxs.new_tensor(coords)
        used_images.add(sample_idx)
        assigned.add(j)
        selected_repr.append(r)

    if len(assigned) != len(candidates):
        raise RuntimeError("Not enough distinct candidate images for all prototypes. Increase push-top-k.")
    return sum(selected_repr) / len(selected_repr)
