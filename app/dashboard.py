"""
PCG Heart Disease Detector — Streamlit Dashboard (Phase 10)

================================================================================
🔧 REVISION NOTES
================================================================================
This version imports the model architecture, preprocessing pipeline, and
inference/Grad-CAM logic from the shared `src/` package instead of
duplicating them inline. Every fix made previously (correct architecture,
train-time normalization, correct Grad-CAM layer, etc. — see src/model.py,
src/preprocessing.py, src/inference.py for the detailed rationale on each)
now lives in exactly one place, so it can't silently drift out of sync
between the dashboard and the training/evaluation notebooks again.

MODEL_PATH/CONFIG_PATH remain local relative paths, intentionally — adjust
for your deployment environment if needed.
================================================================================
"""

import os
import sys
import json
import tempfile

import streamlit as st
import torch
import numpy as np
import librosa
import matplotlib.pyplot as plt

# Make the project root importable so `from src...` works regardless of
# where Streamlit's own working directory ends up. Streamlit adds the
# SCRIPT's own directory (app/) to sys.path, not the project root — this
# line is what makes `import src` resolve correctly when running
# `streamlit run app/dashboard.py` from anywhere.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src import (
    PCGClassifier,
    preprocess, extract_logmel, segment, signal_quality,
    to_model_input, classify_probability, compute_gradcam,
)

# ── page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="PCG Heart Disease Detector",
    page_icon="🫀",
    layout="wide",
)

# ── constants ─────────────────────────────────────────────────
# Borderline band (in probability space) around the deployed threshold.
# Tune to taste — wider means more recordings get flagged "uncertain"
# instead of a hard NORMAL/ABNORMAL call.
MARGIN = 0.10

MODEL_PATH  = os.path.join(PROJECT_ROOT, "models", "best_model.pt")
CONFIG_PATH = os.path.join(PROJECT_ROOT, "models", "test_results.json")

# ── load config ───────────────────────────────────────────────
with open(CONFIG_PATH) as f:
    config = json.load(f)

_REQUIRED_KEYS = ["threshold", "norm_mean", "norm_std"]
_missing = [k for k in _REQUIRED_KEYS if k not in config]
if _missing:
    raise KeyError(
        f"test_results.json is missing required key(s): {_missing}. "
        "Run `python -m src.sanity_check` from the project root for a "
        "full diagnostic before starting the dashboard."
    )

THRESHOLD = config["threshold"]
NORM_MEAN = config["norm_mean"]
NORM_STD  = config["norm_std"]


# ── load model (cached so it only loads once) ─────────────────
@st.cache_resource
def load_model():
    m = PCGClassifier()
    state_dict = torch.load(MODEL_PATH, map_location="cpu")
    m.load_state_dict(state_dict)   # strict=True — raises loudly on any
                                     # architecture mismatch, instead of
                                     # silently loading a broken model.
    m.eval()
    return m


model = load_model()
device = torch.device("cpu")   # dashboard runs single-window inference on CPU;
                                # switch to CUDA here if deploying on a GPU host.


def make_overlay_figure(logmel, cam, title):
    """`logmel` should be the RAW (unnormalized) array — more human-
    readable in dB than the z-scored version fed to the model."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
    extent = [0, 4, 20, 400]
    kw = dict(aspect="auto", origin="lower", extent=extent)

    axes[0].imshow(logmel, cmap="magma", **kw)
    axes[0].set_title("Log-mel Spectrogram")
    axes[0].set_xlabel("Time (s)"); axes[0].set_ylabel("Frequency (Hz)")

    axes[1].imshow(cam, cmap="jet", vmin=0, vmax=1, **kw)
    axes[1].set_title("Grad-CAM Heatmap")
    axes[1].set_xlabel("Time (s)")

    axes[2].imshow(logmel, cmap="magma", alpha=0.55, **kw)
    axes[2].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1, **kw)
    axes[2].set_title("Overlay")
    axes[2].set_xlabel("Time (s)")

    plt.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    return fig


# ── UI ────────────────────────────────────────────────────────
st.title("🫀 Heart Disease Detection via Phonocardiogram")
st.markdown(
    "Upload a PCG heart sound recording (`.wav`). "
    "The system preprocesses the audio, runs the trained CNN-BiLSTM model, "
    "and explains its prediction using Grad-CAM."
)
st.caption(
    "⚠️ Research prototype only — not a certified medical device. "
    "Results must not be used for clinical diagnosis."
)
st.divider()

uploaded = st.file_uploader("Upload a PCG recording (.wav)", type=["wav"])

if uploaded:
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name
        try:
            y_raw, sr = librosa.load(tmp_path, sr=None)
        finally:
            os.unlink(tmp_path)
    except Exception as e:
        st.error(f"Couldn't read this file as audio ({e}). Please upload a valid .wav recording.")
        st.stop()

    if len(y_raw) == 0:
        st.error("The uploaded file appears to be empty.")
        st.stop()

    with st.spinner("Preprocessing audio..."):
        quality_label, cf = signal_quality(y_raw)
        y_clean = preprocess(y_raw, sr)
        windows = segment(y_clean)

    col1, col2, col3 = st.columns(3)
    col1.metric("Duration", f"{len(y_raw)/sr:.1f}s")
    col2.metric("Windows analysed", len(windows))
    col3.metric("Signal quality", quality_label.upper(),
                delta="usable" if quality_label == "good" else "may affect accuracy",
                delta_color="normal" if quality_label == "good" else "inverse")

    if quality_label == "poor":
        st.warning(
            "⚠️ Signal quality check failed (crest factor outside normal PCG range, "
            "or the recording is near-silent). Results may be unreliable — try "
            "repositioning the sensor. (Coarse heuristic — see src/preprocessing.py.)"
        )

    st.divider()

    # Cheap forward-only pass over ALL windows. Grad-CAM (a full backward
    # pass) is only computed later, for the 1-2 windows actually displayed.
    with st.spinner("Running model inference..."):
        all_probs, all_logmels = [], []
        for w in windows:
            lm = extract_logmel(w)                        # raw, for display
            x_t = to_model_input(lm, NORM_MEAN, NORM_STD)  # normalized, for the model
            with torch.no_grad():
                prob = torch.sigmoid(model(x_t)).item()
            all_probs.append(prob)
            all_logmels.append(lm)

        all_probs = np.array(all_probs)
        mean_prob = float(all_probs.mean())
        max_prob = float(all_probs.max())

    detection_prob = max_prob
    prediction = classify_probability(detection_prob, THRESHOLD, MARGIN)

    if prediction == "ABNORMAL":
        confidence = detection_prob
    elif prediction == "NORMAL":
        confidence = 1 - detection_prob
    else:
        confidence = 0.5   # inherently uncertain by definition of the borderline band

    if prediction == "ABNORMAL":
        st.error("🔴 **ABNORMAL** — Possible cardiac abnormality detected")
    elif prediction == "BORDERLINE":
        st.warning(
            "🟡 **BORDERLINE** — Probability is close to the decision threshold. "
            "Further clinical evaluation recommended."
        )
    else:
        st.success("🟢 **NORMAL** — No abnormality detected")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean probability", f"{mean_prob:.3f}")
    c2.metric("Max probability", f"{max_prob:.3f}")
    c3.metric("Decision threshold", f"{THRESHOLD:.3f}")
    c4.metric("Abnormal windows", f"{int((all_probs >= THRESHOLD).sum())} / {len(all_probs)}")

    with st.expander("Per-window probabilities"):
        for i, p in enumerate(all_probs):
            label = "abnormal" if p >= THRESHOLD else "normal"
            st.write(f"Window {i+1}: p={p:.3f} → **{label}**")

    st.divider()

    st.subheader("Grad-CAM Explainability")
    st.markdown(
        "The heatmap shows which time-frequency regions of the spectrogram "
        "most influenced the model's prediction. "
        "**Red/yellow = high influence, blue = low influence.**"
    )

    rep_idx = int(np.argmin(np.abs(all_probs - mean_prob)))
    with st.spinner("Computing Grad-CAM..."):
        x_rep = to_model_input(all_logmels[rep_idx], NORM_MEAN, NORM_STD)
        cam_rep = compute_gradcam(model, x_rep)
    fig = make_overlay_figure(
        all_logmels[rep_idx], cam_rep,
        f"Window {rep_idx+1} of {len(windows)} (p={all_probs[rep_idx]:.3f}, most representative)",
    )
    st.pyplot(fig)
    plt.close(fig)

    if prediction == "ABNORMAL":
        st.markdown("**Most abnormal window:**")
        max_idx = int(np.argmax(all_probs))
        with st.spinner("Computing Grad-CAM..."):
            x_max = to_model_input(all_logmels[max_idx], NORM_MEAN, NORM_STD)
            cam_max = compute_gradcam(model, x_max)
        fig2 = make_overlay_figure(
            all_logmels[max_idx], cam_max,
            f"Window {max_idx+1} — highest p={all_probs[max_idx]:.3f}",
        )
        st.pyplot(fig2)
        plt.close(fig2)

    st.divider()
    st.caption(
        "Model: CNN-BiLSTM with attention | "
        "Trained on PhysioNet/CinC 2016 + CirCor DigiScope 2022 | "
        f"Test AUC: {config.get('test_auc', float('nan')):.4f} | "
        "For research use only"
    )
