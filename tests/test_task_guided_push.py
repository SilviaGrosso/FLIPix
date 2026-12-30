from types import SimpleNamespace
from unittest.mock import Mock

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from pixpnet.data import SubsetWithIdx
from pixpnet.protonets.models.protonet import ProtoNet
from pixpnet.protonets.push import normalized_projection_gaps, push_prototypes
from pixpnet.protonets.push_margin import improves_retrieval_margin
from pixpnet.protonets.task_guided_push import _purity_drop, push_prototypes_with_task_loss


class LatentImages(Dataset):
    def __init__(self):
        self.targets = [0] * 5 + [1] * 5
        self.samples = torch.tensor([0.205, 0.39, 0.39, 0.4, 0.42, 0.795, 0.91, 0.93, 0.95, 0.97])
        self.samples = self.samples.reshape(-1, 1, 1, 1)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.samples[index], self.targets[index]


def test_purity_drop_excludes_both_sources_and_only_penalizes_a_drop():
    image_ids = torch.arange(14)
    labels = torch.tensor([0] * 12 + [1, 1])
    incumbent = torch.arange(14)
    candidate = torch.tensor([0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 11, 12])
    distances = torch.stack([incumbent, candidate], dim=1)

    assert _purity_drop(distances, labels, image_ids, 0, 0, 1) == 0.2
    assert _purity_drop(distances.flip(1), labels, image_ids, 0, 1, 0) == 0


def test_retrieval_margin_uses_shared_anchors_and_patch_specific_negatives():
    ids = torch.arange(14)
    labels = torch.tensor([0] * 8 + [1] * 6)
    incumbent = [0, 0, 1, 2, 3, 4, 5, 100, 6, 7, 8, 9, 10, 100]
    candidate = [1000, 1000, 1, 2, 3, 4, 5, 0, 7.5, 8.5, 9.5, 10.5, 100, 1.5]
    distances = torch.tensor([incumbent, candidate]).T
    assert not improves_retrieval_margin(distances, labels, ids, 0, 0, 1)

    distances[labels == 1, 1] += 1
    assert improves_retrieval_margin(distances, labels, ids, 0, 0, 1)


def test_zero_task_weight_uses_existing_push(monkeypatch):
    from pixpnet.protonets import lit_model

    push = Mock()
    monkeypatch.setattr(lit_model, "push_prototypes", push)
    monkeypatch.setattr(lit_model, "log_pairwise_prototype_distances", Mock())
    protonet = object()
    loader = object()
    config = SimpleNamespace(
        model=SimpleNamespace(class_specific=True),
        train=SimpleNamespace(
            push_task_weight=0.0, push_duplicate_filter="sample",
            push_alpha=0.0, push_beta=0.0, push_top_k=5, readout_push_epochs=0,
        ),
    )
    lit_model.run_push(
        None, SimpleNamespace(model=protonet),
        SimpleNamespace(train_no_aug_dataloader=lambda: loader), config,
    )
    push.assert_called_once_with(
        loader, protonet, class_specific=True, duplicate_filter="sample",
        alpha=0.0, beta=0.0, top_k=5, global_prototypes=None,
    )


def test_task_guided_push_can_preserve_a_patch_with_global_anchor_or_margin_guard(caplog):
    images = LatentImages()
    dataset = SubsetWithIdx(images, list(range(len(images))))
    caplog.set_level("INFO", logger="pixpnet.protonets.task_guided_push")

    features = nn.Identity()
    features.out_channels = 1
    model = ProtoNet(
        features, "identity", None, num_prototypes=2, prototype_dim=1,
        prototype_kernel_size=1, num_classes=2, init_weights=False, readout_type="proto",
    )
    model.add_on_layers = nn.Identity()
    original = torch.tensor([0.2, 0.8]).reshape_as(model.prototype_vectors)
    loader = DataLoader(dataset, batch_size=3)
    targets = torch.tensor(images.targets)
    global_prototypes = images.samples[[0, 5]]
    task_settings = (
        None,  # Original push
        {},
        {"alpha": 0.25},  # Round 0 has no learned global reference.
        {"alpha": 25.0, "global_prototypes": global_prototypes},
        {"margin_guard": True},
    )
    outputs = []
    for settings in task_settings:
        model.set_prototypes(original)
        if settings is not None:
            model.features.eval()
            push_prototypes_with_task_loss(
                loader, model, weight=5.0, top_k=3, duplicate_filter="sample", **settings,
            )
            assert model.training and not model.features.training
        else:
            push_prototypes(loader, model, duplicate_filter="sample")
        selected_ids = model.corresponding_sample_idxs.tolist()
        assert len(set(selected_ids)) == 2
        assert [images.targets[i] for i in selected_ids] == [0, 1]
        with torch.no_grad():
            logits = model(images.samples)["logits"]
            ce = F.cross_entropy(logits, targets).item()
            pushed_gaps = model._last_pre_push_projection_gaps
            torch.testing.assert_close(model.prototype_vectors, images.samples[selected_ids])
            model.set_prototypes(original)
            torch.testing.assert_close(pushed_gaps, normalized_projection_gaps(model, images.samples[selected_ids]))
        outputs.append((selected_ids[0], ce))

    assert caplog.text.count("train_images=10") == 4
    assert outputs[0][0] == 0
    assert outputs[1][0] in {1, 2}
    assert outputs[1][1] < outputs[0][1]
    assert outputs[2] == outputs[1]
    assert outputs[3][0] == outputs[0][0]
    assert outputs[4][0] == outputs[0][0]
    assert outputs[4][1] <= outputs[0][1]
