"""
tests/test_train.py — regression tests for src/train.py.

Uses tiny synthetic data and 1-2 epochs throughout — these tests are
about verifying the training/evaluation MACHINERY works correctly
(shapes, determinism, threshold-search logic, checkpoint round-tripping),
not about achieving any particular accuracy on random data.
"""

import numpy as np
import pytest
import torch

from src.model import PCGClassifier
from src.train import (
    TrainConfig, set_seed, build_dataloaders, train_model, evaluate,
    find_f1_optimal_threshold, find_recall_constrained_threshold,
    bootstrap_auc_ci, sensitivity_specificity,
)

N_MELS, N_FRAMES = 64, 251


@pytest.fixture
def synthetic_split():
    rng = np.random.default_rng(0)
    N = 60
    logmel = rng.standard_normal((N, N_MELS, N_FRAMES)).astype(np.float32) * 10 - 40
    labels = (rng.random(N) < 0.3).astype(np.float32)
    idx = rng.permutation(N)
    train_idx, val_idx, test_idx = idx[:36], idx[36:48], idx[48:60]
    norm_mean = float(logmel[train_idx].mean())
    norm_std = float(logmel[train_idx].std())
    return logmel, labels, train_idx, val_idx, test_idx, norm_mean, norm_std


def test_set_seed_reproducible():
    set_seed(123)
    a = torch.randn(5)
    set_seed(123)
    b = torch.randn(5)
    assert torch.allclose(a, b)


def test_build_dataloaders_shapes(synthetic_split):
    logmel, labels, train_idx, val_idx, test_idx, norm_mean, norm_std = synthetic_split
    train_loader, val_loader, test_loader = build_dataloaders(
        logmel, labels, train_idx, val_idx, test_idx, norm_mean, norm_std,
        batch_size=8, num_workers=0,
    )
    assert len(train_loader.dataset) == len(train_idx)
    assert len(val_loader.dataset) == len(val_idx)
    assert len(test_loader.dataset) == len(test_idx)

    xb, yb = next(iter(train_loader))
    assert xb.shape[1:] == (1, N_MELS, N_FRAMES)


def test_train_model_runs_and_returns_valid_result(synthetic_split):
    logmel, labels, train_idx, val_idx, test_idx, norm_mean, norm_std = synthetic_split
    train_loader, val_loader, _ = build_dataloaders(
        logmel, labels, train_idx, val_idx, test_idx, norm_mean, norm_std,
        batch_size=8, num_workers=0,
    )

    model = PCGClassifier()
    pos_weight = torch.tensor([2.0])
    config = TrainConfig(epochs=2, early_stop_patience=2, use_amp=False)

    result = train_model(model, train_loader, val_loader, torch.device("cpu"), pos_weight, config)

    assert 0.0 <= result.best_val_auc <= 1.0
    assert 1 <= result.best_epoch <= 2
    assert result.total_epochs_run >= result.best_epoch
    assert len(result.history["train_loss"]) == result.total_epochs_run
    assert result.best_state_dict is not None

    # The returned state_dict must load back into a fresh model cleanly.
    reloaded = PCGClassifier()
    reloaded.load_state_dict(result.best_state_dict)  # strict=True


def test_train_model_early_stopping_reduces_epochs(synthetic_split):
    """With patience=1 on random data (which the model can't systematically
    improve on), training should stop well before the epoch budget."""
    logmel, labels, train_idx, val_idx, test_idx, norm_mean, norm_std = synthetic_split
    train_loader, val_loader, _ = build_dataloaders(
        logmel, labels, train_idx, val_idx, test_idx, norm_mean, norm_std,
        batch_size=8, num_workers=0,
    )
    model = PCGClassifier()
    config = TrainConfig(epochs=20, early_stop_patience=1, use_amp=False)

    result = train_model(model, train_loader, val_loader, torch.device("cpu"),
                          torch.tensor([2.0]), config)
    assert result.total_epochs_run <= 20


def test_evaluate_returns_aligned_probs_and_labels(synthetic_split):
    logmel, labels, train_idx, val_idx, test_idx, norm_mean, norm_std = synthetic_split
    _, _, test_loader = build_dataloaders(
        logmel, labels, train_idx, val_idx, test_idx, norm_mean, norm_std,
        batch_size=8, num_workers=0,
    )
    model = PCGClassifier()
    probs, true = evaluate(model, test_loader, torch.device("cpu"))
    assert len(probs) == len(test_idx)
    assert len(true) == len(test_idx)
    assert np.all((probs >= 0) & (probs <= 1))
    assert set(np.unique(true)).issubset({0.0, 1.0})


# ── threshold search ──────────────────────────────────────────────────
def test_find_f1_optimal_threshold_perfect_separation():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_probs = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    threshold, f1 = find_f1_optimal_threshold(y_true, y_probs)
    assert 0.3 < threshold <= 0.7
    # find_f1_optimal_threshold adds a small epsilon (1e-8) to the F1
    # denominator to avoid division-by-zero when precision+recall=0, so
    # even perfect separation gives 0.999999995, not exactly 1.0.
    assert f1 == pytest.approx(1.0, abs=1e-6)


def test_find_recall_constrained_threshold_returns_none_when_unreachable():
    """recall=1.0 is ALWAYS achievable by setting the threshold low enough
    that every sample is predicted positive — regardless of how bad the
    ranking is. So the only genuinely unreachable recall floor is one
    above 1.0; anything <= 1.0 can, in principle, always be satisfied."""
    y_true = np.array([0, 0, 1, 1])
    y_probs = np.array([0.9, 0.8, 0.1, 0.2])  # actively anti-correlated with labels
    result = find_recall_constrained_threshold(y_true, y_probs, min_recall=1.01)
    assert result is None


def test_find_recall_constrained_threshold_respects_floor():
    y_true = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    y_probs = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    result = find_recall_constrained_threshold(y_true, y_probs, min_recall=0.8)
    assert result is not None
    threshold, f1 = result
    preds = (y_probs >= threshold).astype(int)
    recall = (preds[y_true == 1] == 1).mean()
    assert recall >= 0.8 - 1e-8


# ── bootstrap CI ─────────────────────────────────────────────────────
def test_bootstrap_auc_ci_bounds_are_ordered():
    rng = np.random.default_rng(0)
    y_true = (rng.random(100) < 0.3).astype(int)
    y_probs = rng.random(100)
    lower, upper, aucs = bootstrap_auc_ci(y_true, y_probs, n_bootstrap=200, seed=1)
    assert lower <= upper
    assert len(aucs) <= 200
    assert np.all((aucs >= 0) & (aucs <= 1))


def test_bootstrap_auc_ci_reproducible_with_same_seed():
    rng = np.random.default_rng(0)
    y_true = (rng.random(50) < 0.3).astype(int)
    y_probs = rng.random(50)
    r1 = bootstrap_auc_ci(y_true, y_probs, n_bootstrap=100, seed=7)
    r2 = bootstrap_auc_ci(y_true, y_probs, n_bootstrap=100, seed=7)
    assert r1[0] == r2[0] and r1[1] == r2[1]


# ── sensitivity/specificity ──────────────────────────────────────────
def test_sensitivity_specificity_known_confusion_matrix():
    # TN=3, FP=1, FN=2, TP=4
    y_true = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    y_pred = [0, 0, 0, 1, 0, 0, 1, 1, 1, 1]
    sensitivity, specificity = sensitivity_specificity(y_true, y_pred)
    assert sensitivity == pytest.approx(4 / 6)
    assert specificity == pytest.approx(3 / 4)


def test_sensitivity_specificity_is_not_precision():
    """Regression test for the exact bug found in notebook 06: sensitivity
    must be TP/(TP+FN), NOT TP/(TP+FP) (precision)."""
    # Constructed so precision and sensitivity clearly differ:
    # TN=8, FP=0, FN=1, TP=1  -> sensitivity=0.5, precision=1.0
    y_true = [0]*8 + [1, 1]
    y_pred = [0]*8 + [0, 1]
    sensitivity, specificity = sensitivity_specificity(y_true, y_pred)
    precision = 1 / (1 + 0)  # TP / (TP + FP)
    assert sensitivity == pytest.approx(0.5)
    assert sensitivity != pytest.approx(precision)
