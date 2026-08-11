#!/usr/bin/env python3
"""
predict_cli.py — command-line inference for the PCG Heart Disease Detector.

Runs the exact same pipeline as app/dashboard.py (preprocessing, model,
decision threshold, optional Grad-CAM) against a .wav file from the
command line — no browser/Streamlit session required. Useful for batch
scripting, quick checks, or CI smoke tests.

Usage:
    python predict_cli.py path/to/recording.wav
    python predict_cli.py path/to/recording.wav --gradcam
    python predict_cli.py path/to/recording.wav --json
"""

import argparse
import json
import os
import sys

import numpy as np
import librosa
import torch

# Make the project root importable, same fix app/dashboard.py needs —
# this script can be invoked from any working directory.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src import (
    PCGClassifier,
    preprocess, extract_logmel, segment, signal_quality,
    to_model_input, classify_probability, compute_gradcam,
)

MARGIN = 0.10   # kept identical to app/dashboard.py's MARGIN


def load_config_and_model(model_path: str, config_path: str):
    with open(config_path) as f:
        config = json.load(f)

    required = ["threshold", "norm_mean", "norm_std"]
    missing = [k for k in required if k not in config]
    if missing:
        raise KeyError(
            f"{config_path} is missing required key(s): {missing}. "
            "Run `python -m src.sanity_check` for a full diagnostic."
        )

    model = PCGClassifier()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))  # strict=True
    model.eval()
    return model, config


def _make_overlay_figure(logmel, cam, title):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
    extent = [0, 4, 20, 400]
    kw = dict(aspect="auto", origin="lower", extent=extent)

    axes[0].imshow(logmel, cmap="magma", **kw)
    axes[0].set_title("Log-mel Spectrogram")
    axes[0].set_ylabel("Frequency (Hz)")

    axes[1].imshow(cam, cmap="jet", vmin=0, vmax=1, **kw)
    axes[1].set_title("Grad-CAM Heatmap")

    axes[2].imshow(logmel, cmap="magma", alpha=0.55, **kw)
    axes[2].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1, **kw)
    axes[2].set_title("Overlay")

    for ax in axes:
        ax.set_xlabel("Time (s)")
    plt.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    return fig


def predict(wav_path: str, model, config: dict, save_gradcam_dir: str = None) -> dict:
    y_raw, sr = librosa.load(wav_path, sr=None)
    if len(y_raw) == 0:
        raise ValueError(f"{wav_path} appears to be empty")

    quality_label, cf = signal_quality(y_raw)
    y_clean = preprocess(y_raw, sr)
    windows = segment(y_clean)

    norm_mean, norm_std = config["norm_mean"], config["norm_std"]
    threshold = config["threshold"]

    all_probs, all_logmels = [], []
    for w in windows:
        lm = extract_logmel(w)
        x_t = to_model_input(lm, norm_mean, norm_std)
        with torch.no_grad():
            prob = torch.sigmoid(model(x_t)).item()
        all_probs.append(prob)
        all_logmels.append(lm)

    all_probs = np.array(all_probs)
    mean_prob, max_prob = float(all_probs.mean()), float(all_probs.max())
    prediction = classify_probability(max_prob, threshold, MARGIN)

    result = {
        "file": wav_path,
        "duration_sec": round(len(y_raw) / sr, 2),
        "n_windows": len(windows),
        "signal_quality": quality_label,
        "crest_factor": round(float(cf), 2),
        "mean_probability": round(mean_prob, 4),
        "max_probability": round(max_prob, 4),
        "threshold": threshold,
        "prediction": prediction,
        "per_window_probabilities": [round(float(p), 4) for p in all_probs],
    }

    if save_gradcam_dir:
        os.makedirs(save_gradcam_dir, exist_ok=True)
        rep_idx = int(np.argmin(np.abs(all_probs - mean_prob)))
        x_rep = to_model_input(all_logmels[rep_idx], norm_mean, norm_std)
        cam = compute_gradcam(model, x_rep)
        fig = _make_overlay_figure(
            all_logmels[rep_idx], cam,
            f"Window {rep_idx + 1}/{len(windows)} (p={all_probs[rep_idx]:.3f})",
        )
        base = os.path.splitext(os.path.basename(wav_path))[0]
        out_path = os.path.join(save_gradcam_dir, f"{base}_gradcam.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        import matplotlib.pyplot as plt
        plt.close(fig)
        result["gradcam_path"] = out_path

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Run PCG abnormality detection on a .wav recording."
    )
    parser.add_argument("wav_path", help="Path to a .wav PCG recording")
    parser.add_argument("--gradcam", action="store_true",
                         help="Save a Grad-CAM overlay image for the most representative window")
    parser.add_argument("--output-dir", default="predictions",
                         help="Directory for Grad-CAM output (default: predictions/)")
    parser.add_argument("--model-path", default=None,
                         help="Override path to best_model.pt (default: models/best_model.pt)")
    parser.add_argument("--config-path", default=None,
                         help="Override path to test_results.json (default: models/test_results.json)")
    parser.add_argument("--json", action="store_true",
                         help="Print machine-readable JSON instead of a formatted report")
    args = parser.parse_args()

    model_path = args.model_path or os.path.join(PROJECT_ROOT, "models", "best_model.pt")
    config_path = args.config_path or os.path.join(PROJECT_ROOT, "models", "test_results.json")

    try:
        model, config = load_config_and_model(model_path, config_path)
    except Exception as e:
        print(f"Setup error: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        result = predict(
            args.wav_path, model, config,
            save_gradcam_dir=args.output_dir if args.gradcam else None,
        )
    except Exception as e:
        print(f"Prediction error: {e}", file=sys.stderr)
        sys.exit(1)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"\nFile:             {result['file']}")
        print(f"Duration:         {result['duration_sec']}s")
        print(f"Windows analysed: {result['n_windows']}")
        print(f"Signal quality:   {result['signal_quality']} (crest factor {result['crest_factor']})")
        print(f"Mean probability: {result['mean_probability']:.4f}")
        print(f"Max probability:  {result['max_probability']:.4f}")
        print(f"Threshold:        {result['threshold']}")
        print(f"\nPrediction: {result['prediction']}")
        if "gradcam_path" in result:
            print(f"Grad-CAM saved:   {result['gradcam_path']}")

    sys.exit(0)


if __name__ == "__main__":
    main()
