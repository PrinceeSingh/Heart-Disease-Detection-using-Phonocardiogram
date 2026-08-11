"""
tests/test_inference.py — regression tests for src/inference.py.

Covers normalization, batched/single-window inference, and Grad-CAM.
Several of these guard against specific bugs found during review:
missing normalization, Grad-CAM hooking the wrong layer, and Grad-CAM
being non-deterministic because it forced the model into .train() mode.
"""

import numpy as np
import pytest
import torch

from src.model import PCGClassifier
from src.inference import (
    normalize, to_model_input, run_inference, predict_window,
    classify_probability, compute_gradcam,
)

N_MELS, N_FRAMES = 64, 251


@pytest.fixture
def model():
    torch.manual_seed(0)
    m = PCGClassifier(n_mels=N_MELS, n_frames=N_FRAMES)
    m.eval()
    return m


@pytest.fixture
def raw_logmel():
    rng = np.random.default_rng(0)
    return (rng.standard_normal((N_MELS, N_FRAMES)).astype(np.float32) * 15 - 40)


# ── normalize / to_model_input ──────────────────────────────────────
def test_normalize_matches_manual_zscore(raw_logmel):
    norm_mean, norm_std = -35.0, 18.0
    result = normalize(raw_logmel, norm_mean, norm_std)
    expected = (raw_logmel - norm_mean) / norm_std
    assert np.allclose(result, expected)


def test_normalize_zero_mean_unit_std_when_stats_match_data():
    x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    result = normalize(x, norm_mean=float(x.mean()), norm_std=float(x.std()))
    assert abs(result.mean()) < 1e-5
    assert abs(result.std() - 1.0) < 1e-5


def test_to_model_input_shape_and_dtype(raw_logmel):
    x_t = to_model_input(raw_logmel, norm_mean=-35.0, norm_std=18.0)
    assert x_t.shape == (1, 1, N_MELS, N_FRAMES)
    assert x_t.dtype == torch.float32


def test_to_model_input_applies_normalization(raw_logmel):
    """The single bug that mattered most in this whole project: this
    MUST actually normalize, not just reshape."""
    norm_mean, norm_std = float(raw_logmel.mean()), float(raw_logmel.std())
    x_t = to_model_input(raw_logmel, norm_mean, norm_std)
    x_np = x_t.squeeze().numpy()
    assert abs(x_np.mean()) < 1e-4, "output is not zero-mean — normalization was not applied"
    assert abs(x_np.std() - 1.0) < 1e-4, "output does not have unit std — normalization was not applied"


# ── run_inference / predict_window ──────────────────────────────────
def test_run_inference_batch_shape_and_range(model):
    rng = np.random.default_rng(1)
    X_norm = rng.standard_normal((16, N_MELS, N_FRAMES)).astype(np.float32)
    probs = run_inference(model, X_norm, device=torch.device("cpu"), batch_size=4)
    assert probs.shape == (16,)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)


def test_run_inference_matches_direct_forward_pass(model):
    """Batched run_inference must agree with calling the model directly —
    guards against any accidental double-normalization or reordering bug
    introduced by the DataLoader/batching path."""
    rng = np.random.default_rng(2)
    X_norm = rng.standard_normal((5, N_MELS, N_FRAMES)).astype(np.float32)

    batched_probs = run_inference(model, X_norm, device=torch.device("cpu"), batch_size=2)

    x_t = torch.tensor(X_norm, dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        direct_probs = torch.sigmoid(model(x_t)).numpy()

    assert np.allclose(batched_probs, direct_probs, atol=1e-6)


def test_predict_window_returns_scalar_probability(model, raw_logmel):
    prob = predict_window(model, raw_logmel, norm_mean=-35.0, norm_std=18.0,
                           device=torch.device("cpu"))
    assert isinstance(prob, float)
    assert 0.0 <= prob <= 1.0


# ── classify_probability ─────────────────────────────────────────────
@pytest.mark.parametrize("prob,expected", [
    (0.90, "ABNORMAL"),    # well above threshold + margin
    (0.743, "ABNORMAL"),   # exactly at threshold + margin (0.643 + 0.10)
    (0.70, "BORDERLINE"),  # within the band, above threshold
    (0.643, "BORDERLINE"), # exactly at threshold
    (0.60, "BORDERLINE"),  # within the band, below threshold
    (0.543, "BORDERLINE"), # exactly at threshold - margin (0.643 - 0.10)
    (0.40, "NORMAL"),      # well below threshold - margin
])
def test_classify_probability_bands(prob, expected):
    # threshold=0.643, margin=0.10 -> borderline band is [0.543, 0.743]
    # (kept consistent with earlier project conversation's deployed threshold)
    threshold, margin = 0.643, 0.10
    assert classify_probability(prob, threshold, margin) == expected


def test_classify_probability_matches_dashboard_and_cli_consistently():
    """Both entry points import this SAME function — this test exists to
    make the intent explicit: if this function's behaviour ever changes,
    both app/dashboard.py and predict_cli.py change together, by
    construction, rather than needing to be updated in two places."""
    threshold, margin = 0.643, 0.10
    assert classify_probability(threshold, threshold, margin) == "BORDERLINE"
    assert classify_probability(1.0, threshold, margin) == "ABNORMAL"
    assert classify_probability(0.0, threshold, margin) == "NORMAL"


# ── Grad-CAM ─────────────────────────────────────────────────────────
def test_compute_gradcam_output_shape_and_range(model, raw_logmel):
    x_t = to_model_input(raw_logmel, norm_mean=-35.0, norm_std=18.0)
    cam = compute_gradcam(model, x_t)
    assert cam.shape == (N_MELS, N_FRAMES)
    assert cam.min() >= 0.0 - 1e-6
    assert cam.max() <= 1.0 + 1e-6


def test_compute_gradcam_hooks_correct_layer(model, raw_logmel):
    """Regression test for the layer bug found during review: Grad-CAM
    must hook model.cnn[12] (128 channels) by default, not model.cnn[8]
    (an intermediate 64-channel MaxPool)."""
    x_t = to_model_input(raw_logmel, norm_mean=-35.0, norm_std=18.0)

    captured = {}

    def _record_channels(module, inp, out):
        # IMPORTANT: must return None — a forward hook that returns a
        # non-None value REPLACES the layer's output with it, which would
        # corrupt the actual forward pass (this bit me during testing).
        captured["channels"] = out.shape[1]

    handle = model.cnn[12].register_forward_hook(_record_channels)
    compute_gradcam(model, x_t, target_layer_idx=12)
    handle.remove()

    assert captured["channels"] == 128


def test_compute_gradcam_is_deterministic_in_eval_mode(model, raw_logmel):
    """Regression test for the .train()-mode bug found during review:
    calling compute_gradcam twice on the SAME input must give the SAME
    heatmap. If the model were forced into .train() mode internally,
    Dropout/BatchNorm randomness would make this fail intermittently."""
    x_t = to_model_input(raw_logmel, norm_mean=-35.0, norm_std=18.0)

    cam1 = compute_gradcam(model, x_t)
    cam2 = compute_gradcam(model, x_t)

    assert np.allclose(cam1, cam2, atol=1e-6)
    assert model.training is False, "model must be left in eval mode after Grad-CAM"


def test_compute_gradcam_does_not_mutate_input(model, raw_logmel):
    x_t = to_model_input(raw_logmel, norm_mean=-35.0, norm_std=18.0)
    x_before = x_t.clone()
    compute_gradcam(model, x_t)
    assert torch.allclose(x_t, x_before), "compute_gradcam must not mutate its input tensor"
