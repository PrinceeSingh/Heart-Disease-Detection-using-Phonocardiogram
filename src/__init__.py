"""
src — shared PCG project code: model architecture, preprocessing/feature
extraction, and inference (normalization, batched evaluation, Grad-CAM).

This package exists so the dashboard, any batch-evaluation scripts, and
future training code all import the SAME implementation instead of each
keeping their own copy that can silently drift out of sync — which is
exactly how several bugs made it into earlier versions of this project
(a mismatched model architecture, missing normalization, a Grad-CAM hook
on the wrong layer).

Common imports are re-exported here for convenience:

    from src import PCGClassifier, load_trained_model
    from src import preprocess, extract_logmel, segment, signal_quality
    from src import to_model_input, run_inference, compute_gradcam

...but importing directly from the submodule (e.g.
`from src.model import PCGClassifier`) works identically and is
equally fine to use.
"""

from .model import PCGClassifier, load_trained_model
from .preprocessing import (
    TARGET_SR, N_FFT, HOP_LENGTH, N_MELS, FMIN, FMAX, WINDOW_SEC, WINDOW_LEN,
    bandpass_filter, despike, wavelet_denoise, normalize_amplitude,
    preprocess, extract_logmel, segment, signal_quality,
)
from .inference import (
    normalize, to_model_input, run_inference, predict_window,
    classify_probability, compute_gradcam,
)
from .dataset import PCGDataset
from .train import (
    TrainConfig, TrainResult, set_seed, build_dataloaders, train_model,
    evaluate, find_f1_optimal_threshold, find_recall_constrained_threshold,
    bootstrap_auc_ci, sensitivity_specificity,
)

__all__ = [
    "PCGClassifier", "load_trained_model",
    "TARGET_SR", "N_FFT", "HOP_LENGTH", "N_MELS", "FMIN", "FMAX",
    "WINDOW_SEC", "WINDOW_LEN",
    "bandpass_filter", "despike", "wavelet_denoise", "normalize_amplitude",
    "preprocess", "extract_logmel", "segment", "signal_quality",
    "normalize", "to_model_input", "run_inference", "predict_window",
    "classify_probability", "compute_gradcam",
    "PCGDataset",
    "TrainConfig", "TrainResult", "set_seed", "build_dataloaders", "train_model",
    "evaluate", "find_f1_optimal_threshold", "find_recall_constrained_threshold",
    "bootstrap_auc_ci", "sensitivity_specificity",
]
