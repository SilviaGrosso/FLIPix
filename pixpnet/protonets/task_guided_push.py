import torch
import torch.nn.functional as F

from pixpnet.protonets.models.protonet import compute_distances
from pixpnet.protonets.push import (
    _collect_topk_candidates,
    _update_prototypes_on_batch,
    normalized_projection_gaps,
)
from pixpnet.protonets.push_margin import improves_retrieval_margin
from pixpnet.utils import get_logger

logger = get_logger(__name__)


def _purity_drop(distances, labels, image_ids, prototype_class, incumbent_id, candidate_id):
    """Measure a purity@10 drop against the same source-excluded image pool."""
    eligible = (image_ids != incumbent_id) & (image_ids != candidate_id)
    labels = labels[eligible]
    k = min(10, labels.numel())
    if k == 0:
        return 0.0
    nearest = distances[eligible].argsort(dim=0, stable=True)[:k]
    incumbent_hits, candidate_hits = (labels[nearest] == prototype_class).sum(dim=0).tolist()
    return max(incumbent_hits - candidate_hits, 0) / k


def _normalized_gap(reference, patch):
    denominator = reference.norm(dim=-1) + patch.norm(dim=-1) + torch.finfo(reference.dtype).eps
    return ((reference - patch).norm(dim=-1) / denominator).clamp(0, 1)


def _refine_assignments(
    protonet, assignments, candidates, train_batches, *,
    weight, purity_weight, duplicate_filter, alpha, global_prototypes, margin_guard,
):
    distances, patches, sample_ids, coords = assignments
    used_images = set(sample_ids[torch.isfinite(distances)].tolist())
    for j in (~torch.isfinite(distances)).nonzero(as_tuple=True)[0].tolist():
        # The standard streaming assignment can leave a slot empty when earlier
        # batches keep replacing already assigned prototypes.
        for distance, image_id, bounds, patch in candidates[j]:
            if duplicate_filter == "sample" and image_id in used_images:
                continue
            distances[j], patches[j] = distance, patch
            sample_ids[j], coords[j] = image_id, coords.new_tensor(bounds)
            used_images.add(image_id)
            break
        else:
            raise ValueError("Task-guided push could not assign distinct images. Increase train.push-top-k.")

    initial_gaps = normalized_projection_gaps(protonet, patches)
    if global_prototypes is not None:
        global_prototypes = global_prototypes.flatten(1)
        initial_global_gaps = _normalized_gap(global_prototypes, patches.flatten(1))
    bank = torch.cat([patches, torch.stack([candidate[3] for pool in candidates for candidate in pool])])
    device = patches.device
    similarities = []
    labels = []
    use_retrieval = purity_weight or margin_guard
    retrieval_distances = []
    image_ids = []
    for batch_ids, features, targets in train_batches:
        features = features.to(device)
        # Bound the number of spatial distance maps in memory at once.
        pooled = torch.cat([
            compute_distances("l2", features, vectors, protonet.ones[:1]).flatten(2).amin(2)
            for vectors in bank.split(32)
        ], dim=1)
        similarities.append(protonet.dist_2_sim(pooled))
        labels.append(targets.to(device))
        if use_retrieval:
            retrieval_distances.append(pooled)
            image_ids.append(batch_ids.to(device))
    similarities = torch.cat(similarities)
    labels = torch.cat(labels)
    if use_retrieval:
        retrieval_distances = torch.cat(retrieval_distances)
        image_ids = torch.cat(image_ids)
        prototype_classes = protonet.prototype_class_identity.argmax(dim=1)
    activations = similarities[:, : len(candidates)].clone()
    logits = protonet.last_layer(activations)
    ce = F.cross_entropy(logits.float(), labels).item()
    initial_ce = ce
    initial_accuracy = (logits.argmax(dim=1) == labels).float().mean().item()
    if not torch.isfinite(logits).all():
        raise RuntimeError("Task-guided push received non-finite logits on its training images.")

    changed = 0
    purity_changed = 0
    margin_checked = 0
    margin_passed = 0
    offset = len(candidates)
    for j, pool in enumerate(candidates):
        trial = activations.clone()
        best_delta = 0.0
        best = None
        unpenalized_delta = 0.0
        unpenalized_column = None
        reference = protonet.prototype_vectors[j].flatten()
        incumbent_id = sample_ids[j].item()
        incumbent_bounds = tuple(coords[j].tolist())
        for column, (_, image_id, bounds, patch) in enumerate(pool, start=offset):
            if duplicate_filter == "sample" and image_id != incumbent_id and image_id in used_images:
                continue
            if image_id == incumbent_id and bounds == incumbent_bounds:
                continue
            trial[:, j] = similarities[:, column]
            trial_ce = F.cross_entropy(protonet.last_layer(trial).float(), labels).item()
            gap = _normalized_gap(reference, patch.flatten()).item()
            delta = gap - initial_gaps[j].item() + weight * (trial_ce - ce)
            if global_prototypes is not None:
                global_gap = _normalized_gap(global_prototypes[j], patch.flatten()).item()
                delta += alpha * (global_gap - initial_global_gaps[j].item())
            if margin_guard:
                if trial_ce >= ce or delta >= 0:
                    continue
                margin_checked += 1
                if not improves_retrieval_margin(
                    retrieval_distances[:, (j, column)], labels, image_ids,
                    prototype_classes[j], incumbent_id, image_id,
                ):
                    continue
                margin_passed += 1
            if purity_weight:
                if delta < unpenalized_delta:
                    unpenalized_delta, unpenalized_column = delta, column
                if delta >= best_delta:
                    continue
                delta += purity_weight * _purity_drop(
                    retrieval_distances[:, (j, column)], labels, image_ids,
                    prototype_classes[j], incumbent_id, image_id,
                )
            if delta < best_delta:
                best_delta = delta
                best = (column, image_id, bounds, patch, trial_ce)
        offset += len(pool)
        if purity_weight and unpenalized_column != (best[0] if best is not None else None):
            purity_changed += 1
        if best is not None:
            column, image_id, bounds, patch, ce = best
            used_images.discard(incumbent_id)
            used_images.add(image_id)
            activations[:, j] = similarities[:, column]
            patches[j], sample_ids[j], coords[j] = patch, image_id, coords.new_tensor(bounds)
            changed += 1

    final_logits = protonet.last_layer(activations)
    final_accuracy = (final_logits.argmax(dim=1) == labels).float().mean().item()
    logger.info(
        "Task-guided push: weight=%g, train_images=%d, swaps=%d/%d, train_CE=%.6f->%.6f, train_accuracy=%.4f->%.4f",
        weight, len(labels), changed, len(candidates), initial_ce, ce, initial_accuracy, final_accuracy,
    )
    if purity_weight:
        logger.info(
            "Task-guided purity: weight=%g, changed_choices=%d/%d",
            purity_weight, purity_changed, len(candidates),
        )
    if margin_guard:
        logger.info(
            "Task-guided margin: passed_candidates=%d/%d, swaps=%d/%d",
            margin_passed, margin_checked, changed, len(candidates),
        )
    if global_prototypes is not None:
        final_global_gaps = _normalized_gap(global_prototypes, patches.flatten(1))
        logger.info(
            "Task-guided anchor: alpha=%g, mean_global_gap=%.6f->%.6f",
            alpha, initial_global_gaps.mean().item(), final_global_gaps.mean().item(),
        )
    elif alpha:
        logger.info("Task-guided anchor: alpha_eff=0 (no global prototype snapshot)")


@torch.no_grad()
def push_prototypes_with_task_loss(
    dataloader, protonet, *, weight, top_k, duplicate_filter,
    purity_weight=0.0, alpha=0.0, global_prototypes=None, margin_guard=False,
):
    """Project and score swaps on the full local unaugmented training set."""
    if duplicate_filter == "none":
        duplicate_filter = None

    vectors = protonet.prototype_vectors
    if not alpha:
        global_prototypes = None
    if global_prototypes is not None:
        if global_prototypes.shape != vectors.shape:
            raise ValueError("Global and local prototype shapes must match.")
        global_prototypes = global_prototypes.to(vectors)
    assignments = (
        vectors.new_full((protonet.num_prototypes,), torch.inf),
        torch.zeros_like(vectors),
        torch.full_like(protonet.corresponding_sample_idxs, -1),
        torch.full_like(protonet.min_fmap_idxs, -1),
    )
    candidates = [[] for _ in range(protonet.num_prototypes)]
    train_batches = []
    training_states = [(module, module.training) for module in protonet.modules()]
    protonet.eval()
    try:
        for sample_ids, images, targets in dataloader:
            features = protonet.conv_features(images.to(vectors.device))
            train_batches.append((sample_ids, features.cpu(), targets))
            targets = targets.to(vectors.device)
            distances = protonet.compute_distances(features)
            _collect_topk_candidates(
                sample_ids, targets, features, distances, protonet, candidates, top_k, True,
            )
            _update_prototypes_on_batch(
                sample_ids, None, targets, protonet, *assignments, True, None,
                protonet.prototype_layer_stride, duplicate_filter, batch_output=(features, distances),
            )

        if not train_batches:
            raise ValueError("Task-guided push requires a nonempty local training set.")
        _refine_assignments(
            protonet, assignments, candidates, train_batches, weight=weight, purity_weight=purity_weight,
            duplicate_filter=duplicate_filter, alpha=alpha, global_prototypes=global_prototypes,
            margin_guard=margin_guard,
        )
        _, patches, sample_ids, coords = assignments
        gaps = normalized_projection_gaps(protonet, patches).cpu()
        protonet.set_prototypes(patches, corresponding_sample_idxs=sample_ids, min_fmap_idxs=coords)
        protonet._last_pre_push_projection_gaps = gaps
    finally:
        for module, was_training in training_states:
            module.training = was_training
