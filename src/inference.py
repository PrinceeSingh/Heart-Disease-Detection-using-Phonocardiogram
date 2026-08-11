"""
src/inference.py — normalization, inference, and Grad-CAM, in exactly one
place.

This is where the "model was trained on normalized input but nothing
downstream ever applied it" bug lived, and separately where Grad-CAM
hooked the wrong CNN layer. Both were found and fixed independently in
notebook 06, notebook 07, and dashboard.py — each time by hand, each time
a risk of drifting back out of sync. Centralizing them here means every
caller (dashboard, batch evaluation, future scripts) gets the same
normalization and the same Grad-CAM target layer automatically.
"""

from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


# ── normalization ───────────────────────────────────────────────────
def normalize(logmel: np.ndarray, norm_mean: float, norm_std: float) -> np.ndarray:
    """
    Applies the SAME z-score normalization used during training — train-
    only norm_mean/norm_std (computed once, saved to test_results.json).
    Works on a single window (n_mels, n_frames) or a whole batch
    (N, n_mels, n_frames) — plain broadcasting handles both.
    """
    return (logmel - norm_mean) / norm_std


def to_model_input(logmel: np.ndarray, norm_mean: float, norm_std: float) -> torch.Tensor:
    """
    Normalizes a single RAW log-mel window and returns a
    (1, 1, n_mels, n_frames) float32 tensor ready for the model.

    `logmel` should be the raw (unnormalized) array from
    src.preprocessing.extract_logmel — keep a separate raw copy around for
    human-readable display (e.g. spectrogram plots); only the copy fed to
    the model should be normalized.
    """
    logmel_norm = normalize(logmel, norm_mean, norm_std)
    return torch.tensor(logmel_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0)


# ── inference ────────────────────────────────────────────────────────
def run_inference(model: torch.nn.Module, X_norm: np.ndarray,
                   device: torch.device, batch_size: int = 256) -> np.ndarray:
    """
    Runs the model over an ALREADY-NORMALIZED (N, n_mels, n_frames) batch
    and returns predicted probabilities as a NumPy array. Used for
    evaluating many windows at once (e.g. the noise-robustness /
    cross-dataset stress tests) — for a single window in an interactive
    context, `to_model_input()` + a direct forward pass is simpler.
    """
    from torch.utils.data import DataLoader, TensorDataset

    X = torch.tensor(X_norm, dtype=torch.float32).unsqueeze(1)   # (N, 1, n_mels, n_frames)
    dl = DataLoader(TensorDataset(X), batch_size=batch_size, shuffle=False)

    all_probs = []
    model.eval()
    with torch.no_grad():
        for (xb,) in dl:
            probs = torch.sigmoid(model(xb.to(device))).cpu().numpy()
            all_probs.extend(probs)
    return np.array(all_probs)


def predict_window(model: torch.nn.Module, logmel: np.ndarray,
                    norm_mean: float, norm_std: float,
                    device: torch.device) -> float:
    """Convenience wrapper: raw single window -> predicted probability."""
    x = to_model_input(logmel, norm_mean, norm_std).to(device)
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(x)).item()


def classify_probability(detection_prob: float, threshold: float, margin: float = 0.10) -> str:
    """
    Maps a detection probability to one of "ABNORMAL", "BORDERLINE", or
    "NORMAL" using a borderline band of width `margin` centered on
    `threshold`. Shared by every entry point (dashboard, CLI, future
    batch scripts) so the decision boundary can't silently drift out of
    sync between them — this was exactly the kind of duplication that
    caused earlier bugs in this project.

    - detection_prob >= threshold + margin  -> "ABNORMAL"
    - threshold - margin <= detection_prob < threshold + margin -> "BORDERLINE"
    - detection_prob < threshold - margin -> "NORMAL"
    """
    if detection_prob >= threshold + margin:
        return "ABNORMAL"
    elif detection_prob >= threshold - margin:
        return "BORDERLINE"
    else:
        return "NORMAL"


# ── Grad-CAM ─────────────────────────────────────────────────────────
def compute_gradcam(model: torch.nn.Module, x_tensor: torch.Tensor,
                     target_layer_idx: int = 12) -> np.ndarray:
    """
    Gradient-weighted Class Activation Mapping.

    `x_tensor` must already be normalized (see `to_model_input()`) and on
    the correct device — this function does not normalize internally.

    `target_layer_idx=12` hooks `model.cnn[12]`, the last ReLU after the
    final Conv2d block (128 channels) — the correct target. `model.cnn[8]`
    (an intermediate 64-channel MaxPool) was a bug found during review and
    should never be used; both layers happen to share the same spatial
    resolution, which is exactly why that bug was easy to miss visually
    but wrong semantically.

    Disables cuDNN for just the backward call, keeping the model in true
    `.eval()` mode throughout (correct, deterministic BatchNorm/Dropout
    behaviour) while avoiding a real cuDNN limitation ("cudnn RNN backward
    can only be called in training mode") that only manifests on GPU — a
    no-op on CPU-only deployments.
    """
    activations, gradients = {}, {}

    def fwd_hook(module, inp, out):
        activations["v"] = out.detach()

    def bwd_hook(module, grad_in, grad_out):
        gradients["v"] = grad_out[0].detach()

    target_layer = model.cnn[target_layer_idx]
    handle_f = target_layer.register_forward_hook(fwd_hook)
    handle_b = target_layer.register_full_backward_hook(bwd_hook)

    model.eval()
    x = x_tensor.clone().requires_grad_(True)

    try:
        with torch.backends.cudnn.flags(enabled=False):
            logit = model(x)
            model.zero_grad()
            logit.backward()
    finally:
        handle_f.remove()
        handle_b.remove()

    weights = gradients["v"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * activations["v"]).sum(dim=1, keepdim=True))
    cam = cam.squeeze().cpu().numpy().astype(np.float32)

    n_mels_target, n_frames_target = x_tensor.shape[-2], x_tensor.shape[-1]
    cam = np.array(Image.fromarray(cam).resize(
        (n_frames_target, n_mels_target), Image.BILINEAR
    ))
    mn, mx = cam.min(), cam.max()
    return (cam - mn) / (mx - mn + 1e-8) if mx > mn else cam
