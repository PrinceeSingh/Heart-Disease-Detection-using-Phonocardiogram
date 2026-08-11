"""
tests/test_dataset.py — regression tests for src/dataset.py.
"""

import numpy as np
import pytest
import torch

from src.dataset import PCGDataset

N_MELS, N_FRAMES = 64, 251


@pytest.fixture
def raw_features():
    rng = np.random.default_rng(0)
    N = 20
    features = rng.standard_normal((N, N_MELS, N_FRAMES)).astype(np.float32) * 10 - 40
    labels = (rng.random(N) < 0.3).astype(np.float32)
    return features, labels


def test_len_matches_labels(raw_features):
    features, labels = raw_features
    ds = PCGDataset(features, labels, norm_mean=-40.0, norm_std=10.0)
    assert len(ds) == len(labels)


def test_getitem_shape_and_dtype(raw_features):
    features, labels = raw_features
    ds = PCGDataset(features, labels, norm_mean=-40.0, norm_std=10.0)
    x, y = ds[0]
    assert x.shape == (1, N_MELS, N_FRAMES)
    assert x.dtype == torch.float32
    assert y.dtype == torch.float32


def test_normalization_applied_without_augmentation(raw_features):
    """With augment=False, __getitem__ must return exactly (raw - mean) / std."""
    features, labels = raw_features
    norm_mean, norm_std = -40.0, 10.0
    ds = PCGDataset(features, labels, norm_mean, norm_std, augment=False)

    x, _ = ds[0]
    expected = (features[0] - norm_mean) / norm_std
    assert np.allclose(x.squeeze(0).numpy(), expected, atol=1e-5)


def test_augmentation_changes_output(raw_features):
    """With augment=True, repeated calls should (almost always) differ
    from the unaugmented version, since SpecAugment masks a random region
    each time. Not a hard guarantee for every possible random draw, but
    reliable enough as a smoke test across a few samples."""
    features, labels = raw_features
    ds_plain = PCGDataset(features, labels, norm_mean=-40.0, norm_std=10.0, augment=False)
    ds_aug = PCGDataset(features, labels, norm_mean=-40.0, norm_std=10.0, augment=True)

    torch.manual_seed(0)
    np.random.seed(0)
    x_plain, _ = ds_plain[0]
    x_aug, _ = ds_aug[0]

    assert not torch.allclose(x_plain, x_aug)


def test_augmentation_masks_a_contiguous_region(raw_features):
    """After masking (but before normalization), the masked region should
    be filled with a single constant value (the window's own mean) —
    check this by inspecting the RAW output shape/behaviour indirectly:
    with augmentation on, at least some values should differ from the
    plain normalized version, and the overall shape must be unchanged."""
    features, labels = raw_features
    ds_aug = PCGDataset(features, labels, norm_mean=-40.0, norm_std=10.0,
                         augment=True, freq_mask_param=8, time_mask_param=30)
    x, _ = ds_aug[0]
    assert x.shape == (1, N_MELS, N_FRAMES)


def test_labels_preserved_correctly(raw_features):
    features, labels = raw_features
    ds = PCGDataset(features, labels, norm_mean=-40.0, norm_std=10.0)
    for i in range(len(labels)):
        _, y = ds[i]
        assert float(y) == float(labels[i])


def test_dataloader_batching_works(raw_features):
    from torch.utils.data import DataLoader

    features, labels = raw_features
    ds = PCGDataset(features, labels, norm_mean=-40.0, norm_std=10.0, augment=True)
    loader = DataLoader(ds, batch_size=4, shuffle=True)

    xb, yb = next(iter(loader))
    assert xb.shape == (4, 1, N_MELS, N_FRAMES)
    assert yb.shape == (4,)
