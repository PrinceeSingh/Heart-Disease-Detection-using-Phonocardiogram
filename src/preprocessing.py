"""
src/preprocessing.py — the Phase 3 (cleaning) + Phase 5 (feature
extraction) pipeline, in exactly one place.

This must produce byte-for-byte the same transformation the training
notebooks used, since the model was trained on the output of this exact
pipeline. Import these functions everywhere raw audio needs to become a
model-ready log-mel spectrogram — dashboard, future batch-inference
scripts, tests — instead of re-implementing them.
"""

import numpy as np
import librosa
import pywt
from scipy.signal import butter, filtfilt

# ── pipeline constants (must match training exactly) ──────────────────
TARGET_SR  = 2000
N_FFT      = 256
HOP_LENGTH = 32
N_MELS     = 64
FMIN       = 20
FMAX       = 400
WINDOW_SEC = 4
WINDOW_LEN = int(WINDOW_SEC * TARGET_SR)


def bandpass_filter(y: np.ndarray, sr: int, low: float = 20, high: float = 400) -> np.ndarray:
    """4th-order Butterworth bandpass, isolating the physiologically
    relevant PCG frequency range and rejecting sub-sonic motion artifact
    and high-frequency electronic noise outside that range."""
    nyq = sr / 2
    b, a = butter(4, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, y)


def despike(y: np.ndarray, z_thresh: float = 8) -> np.ndarray:
    """Median-absolute-deviation based despiking: replaces individual
    samples whose robust z-score exceeds z_thresh with the local median of
    their neighbours. Targets sharp transient artifacts (e.g. contact
    noise) without smoothing genuine heart-sound transients, which are
    much broader than single-sample spikes."""
    med = np.median(y)
    mad = np.median(np.abs(y - med)) + 1e-8
    z = np.abs(y - med) / (1.4826 * mad)
    spike_idx = np.where(z > z_thresh)[0]

    y_clean = y.copy()
    for i in spike_idx:
        lo, hi = max(i - 2, 0), min(i + 3, len(y))
        neighbors = np.delete(y[lo:hi], np.where(np.arange(lo, hi) == i))
        if len(neighbors) > 0:
            y_clean[i] = np.median(neighbors)
    return y_clean


def wavelet_denoise(y: np.ndarray, wavelet: str = "db4", level: int = 4) -> np.ndarray:
    """Wavelet soft-thresholding denoise (Donoho-Johnstone universal
    threshold, estimated from the finest detail coefficients' MAD)."""
    coeffs = pywt.wavedec(y, wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    thr = sigma * np.sqrt(2 * np.log(len(y)))
    coeffs[1:] = [pywt.threshold(c, thr, mode="soft") for c in coeffs[1:]]
    return pywt.waverec(coeffs, wavelet)[: len(y)]


def normalize_amplitude(y: np.ndarray) -> np.ndarray:
    """Zero-mean, then true-peak normalize to [-1, 1]."""
    y = y - np.mean(y)
    peak = np.max(np.abs(y))
    return y / peak if peak > 0 else y


def preprocess(y: np.ndarray, sr: int) -> np.ndarray:
    """
    Full Phase 3 cleaning pipeline: resample -> bandpass -> despike ->
    wavelet denoise -> trim silence -> normalize amplitude.

    `y` is the raw audio signal at its original sample rate `sr`.
    Returns a float32 array at TARGET_SR.
    """
    if sr != TARGET_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
    y = bandpass_filter(y, TARGET_SR)
    y = despike(y)
    y = wavelet_denoise(y)
    y, _ = librosa.effects.trim(y, top_db=25)
    y = normalize_amplitude(y)
    return y.astype(np.float32)


def extract_logmel(window: np.ndarray) -> np.ndarray:
    """
    Converts a single cleaned audio window into a RAW (i.e. NOT yet
    z-score normalized — see src/inference.py) log-mel spectrogram.

    `window` must already be at TARGET_SR. Returns a (N_MELS, n_frames)
    float32 array in dB scale (ref=window's own peak).
    """
    mel = librosa.feature.melspectrogram(
        y=window, sr=TARGET_SR, n_fft=N_FFT,
        hop_length=HOP_LENGTH, n_mels=N_MELS,
        fmin=FMIN, fmax=FMAX,
    )
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)


def segment(y: np.ndarray, window_len: int = WINDOW_LEN) -> list[np.ndarray]:
    """
    Splits a cleaned audio signal into fixed-length windows with 50%
    overlap (matching Phase 4's segmentation strategy). Signals shorter
    than one window are zero-padded to `window_len`.
    """
    if len(y) < window_len:
        return [np.pad(y, (0, window_len - len(y)))]

    windows, start = [], 0
    while start + window_len <= len(y):
        windows.append(y[start:start + window_len])
        start += window_len // 2
    return windows


def signal_quality(y: np.ndarray) -> tuple[str, float]:
    """
    Coarse, cheap first-pass quality filter on the CLEANED signal — NOT a
    guarantee of usability, and not a substitute for clinical judgement.

    Known limitation: crest factor alone can be fooled — during the
    project's Grad-CAM review (Phase 9), a genuine false-negative test
    case had a deceptively "good" crest factor despite being a
    noise-dominated recording. This function also checks for near-silence
    as a cheap second signal, but treat "good" as "not obviously broken,"
    not as "trustworthy."

    Returns (label, crest_factor) where label is "good" or "poor".
    """
    rms = np.sqrt(np.mean(y ** 2))
    peak = np.max(np.abs(y))
    cf = peak / (rms + 1e-8)

    if rms < 1e-3:            # near-silent recording
        return "poor", cf
    if cf < 3 or cf > 60:     # heuristic: crest factor 3-60 ~= usable PCG range
        return "poor", cf
    return "good", cf
