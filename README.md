<div align="center">

# 🫀 Heart Disease Detection via Phonocardiogram

**Detecting cardiac abnormalities from digital stethoscope recordings using a CNN-BiLSTM attention network — with noise-robustness testing, cross-dataset validation, and Grad-CAM explainability.**

[![Tests](https://github.com/PrinceeSingh/Heart-Disease-Detection-using-Phonocardiogram/actions/workflows/tests.yml/badge.svg)](https://github.com/PrinceeSingh/Heart-Disease-Detection-using-Phonocardiogram/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-ff4b4b)
![Tests](https://img.shields.io/badge/tests-48%20passing-brightgreen)

[Overview](#overview) •
[Results](#results) •
[Explainability](#explainability-grad-cam) •
[Getting Started](#getting-started) •
[Architecture](#model-architecture) •
[Project Structure](#project-structure)

</div>

---

## Overview

Cardiac auscultation — listening to heart sounds with a stethoscope — is one of the oldest diagnostic tools in medicine, and still one of the most operator-dependent: detecting a subtle murmur takes years of clinical experience that isn't available everywhere. This project builds an automated screening pipeline that takes a raw phonocardiogram (PCG) recording and flags likely abnormalities, with three things most published PCG classifiers skip:

- **Noise robustness testing** — the model is stress-tested against Gaussian, breathing, and motion-artifact noise across 6 SNR levels, and the results are used to derive a concrete minimum-SNR hardware specification.
- **Cross-dataset generalisation** — trained jointly on two structurally different datasets (different populations, different recording equipment, different label schemes) and evaluated on each source separately, not just pooled.
- **Explainability** — every prediction comes with a Grad-CAM heatmap over the log-mel spectrogram, so "the model said abnormal" comes with *where* in the recording it found the signal.

Trained on **[PhysioNet/CinC Challenge 2016](https://physionet.org/content/challenge-2016/1.0.0/)** + **[CirCor DigiScope 2022](https://physionet.org/content/circor-heart-sound/1.0.3/)** — together, roughly 4,000+ recordings spanning adult and pediatric populations.

> ⚠️ **Research prototype.** Not a certified medical device. Not for clinical diagnosis.

---

## Results

> 📊 **Fill in your numbers before publishing:** run the snippet below from the project root and drop the printed values into the table.
> ```bash
> python -c "import json; print(json.dumps(json.load(open('models/test_results.json')), indent=2))"
> ```

| Metric | Value |
|---|---|
| Test AUC | `0.957` |
| Test AUC — PhysioNet 2016 | `0.964` |
| Test AUC — CirCor 2022 | `0.934` |
| Cross-dataset AUC gap | `0.030` |
| Deployed decision threshold | `0.642` *(recall-constrained, not F1-optimal — see [Why this threshold](#why-not-the-f1-optimal-threshold))* |
| Sensitivity @ deployed threshold | `0.850` |
| Specificity @ deployed threshold | `0.914` |

**Noise robustness** (full data in [`results/noise_robustness.csv`](results/noise_robustness.csv)):

<p align="center">
  <img src="results/noise_robustness.png" alt="AUC and F1 vs SNR across Gaussian, breathing, and motion noise" width="800">
</p>

**Learning curves & confusion matrix:**

<p align="center">
  <img src="results/learning_curves.png" alt="Training/validation loss and AUC over epochs" width="410">
  <img src="results/confusion_matrix_deployed.png" alt="Confusion matrix at the deployed threshold" width="360">
</p>

**Cross-dataset breakdown:** full per-source results in [`results/cross_dataset_results.csv`](results/cross_dataset_results.csv).

### Why not the F1-optimal threshold?

This is a screening tool — a missed abnormality (false negative) is more costly than an unnecessary follow-up (false positive). Rather than deploying the threshold that maximizes F1, the deployed threshold is chosen via a **recall-constrained search**: maximize precision subject to a minimum recall floor (default 85%). The full three-way comparison (default / F1-optimal / recall-constrained) and the reasoning behind picking the "elbow" of that trade-off curve is documented in `notebooks/06_model_training_evaluation_gradcam.ipynb`, Step 10c.

---

## Explainability (Grad-CAM)

Every prediction is paired with a Grad-CAM heatmap showing which time-frequency regions of the spectrogram drove the model's decision — hooked at the final convolutional block (128 channels), not an intermediate layer, so it reflects the network's actual highest-level features.

<p align="center">
  <img src="results/gradcam_abnormal.png" alt="Grad-CAM on a correctly classified abnormal recording" width="800">
</p>

**How to read it:** abnormal predictions typically show broad, low-frequency (20–150 Hz) activation *between* heartbeats — where murmur turbulence lives. Normal predictions show narrow, beat-synchronous activation with quiet gaps in between, consistent with clean S1/S2 valve-closure sounds and no surrounding murmur energy. This distinction maps directly onto how cardiologists are taught to listen for murmurs.

<details>
<summary>False-negative case study</summary>
<p align="center">
  <img src="results/gradcam_false_negatives.png" alt="Grad-CAM on missed abnormal cases" width="800">
</p>
Missed cases generally fall into two patterns: an active heatmap in the right (low-frequency, inter-beat) region but a below-threshold probability — a genuine but subtle murmur the model detected but didn't weight strongly enough — versus a near-blank heatmap, meaning the model found essentially no usable signal, most likely a noise-dominated recording.
</details>

Try it yourself:
```bash
python predict_cli.py path/to/recording.wav --gradcam
```

---

## Model Architecture

A CNN extracts local time-frequency patterns from the log-mel spectrogram, a BiLSTM models how those patterns evolve across the recording, and additive attention lets the model focus on the most diagnostically relevant moments rather than averaging over the whole clip uniformly.

```mermaid
flowchart TD
    IN["Log-mel Spectrogram<br/>64 mel bands x 251 frames"] --> C1["Conv2d 1→32, BatchNorm, ReLU<br/>MaxPool 2x2"]
    C1 --> C2["Conv2d 32→64, BatchNorm, ReLU<br/>MaxPool 2x2"]
    C2 --> C3["Conv2d 64→128, BatchNorm, ReLU"]
    C3 --> FC["Frequency Collapse<br/>MaxPool over remaining mel axis"]
    FC --> LSTM["Bidirectional LSTM<br/>2 layers, 64 hidden units"]
    LSTM --> ATT["Additive Attention Pooling<br/>over time"]
    ATT --> CLS["Classifier<br/>128 → 64 → 1"]
    CLS --> OUT["Sigmoid → P(abnormal)"]
```

~308K parameters. Trained with AdamW, `ReduceLROnPlateau`, mixed-precision (AMP), gradient clipping, early stopping on validation AUC, and SpecAugment (frequency/time masking) during training.

---

## Pipeline

```mermaid
flowchart LR
    A["Raw Audio<br/>PhysioNet 2016 + CirCor 2022"] --> B["Preprocessing<br/>Bandpass · Despike · Wavelet Denoise"]
    B --> C["Segmentation<br/>4s windows, 50% overlap"]
    C --> D["Feature Extraction<br/>Log-mel Spectrogram"]
    D --> E["Group-aware Split<br/>StratifiedGroupKFold"]
    E --> F["Train<br/>CNN-BiLSTM + Attention"]
    F --> G["Evaluate & Explain<br/>Threshold Search · Grad-CAM"]
    G --> H["Stress Test<br/>Noise Robustness · Cross-Dataset"]
    H --> I["Deploy<br/>Streamlit Dashboard · CLI"]
```

| Phase | Notebook | What it does |
|---|---|---|
| 1 | `01_Data_Acquisition` | Downloads PhysioNet 2016 + CirCor 2022 |
| 2 | `02_Data_Exploration_Preprocessing` | Bandpass filter, despike, wavelet denoise, resample to 2 kHz, trim, normalize |
| 3 | `03_Segmentation` | Splits cleaned recordings into 4s windows (50% overlap) |
| 4 | `04_Feature_Extraction_And_Split` | Log-mel spectrogram extraction (64 mel bands) |
| 5 | `05_Train_Val_Test` | Group-aware, class-stratified split (`StratifiedGroupKFold`); train-only normalization stats |
| 6 | `06_model_training_evaluation_gradcam` | Trains the model, evaluates on the held-out test set, locks in the deployment threshold, generates Grad-CAM |
| 7 | `07_noise_robustness_cross_dataset` | Stress-tests under synthetic noise, evaluates cross-dataset generalisation |

Every notebook is independently re-runnable end-to-end — no manual cell-reordering required.

---

## Getting Started

```bash
git clone https://github.com/PrinceeSingh/Heart-Disease-Detection-using-Phonocardiogram.git
cd Heart-Disease-Detection-using-Phonocardiogram

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
python -m src.sanity_check       # verifies the checkpoint + config before anything else runs
```

**Run the dashboard:**
```bash
streamlit run app/dashboard.py
```
Upload a `.wav` recording — get a NORMAL / BORDERLINE / ABNORMAL classification with Grad-CAM explanation.

**Or use the CLI, no browser needed:**
```bash
python predict_cli.py path/to/recording.wav --gradcam
```

**Run the test suite:**
```bash
pytest -v      # 48 tests covering model architecture, preprocessing, inference, dataset, and training logic
```

**Retrain locally** (given already-extracted features — see notebooks 04-05 for how those are produced):
```bash
python train_cli.py --features-dir path/to/features --output-dir models
```
Supports `--init-from` to warm-start from an existing checkpoint (e.g. after adding more training data) and `--min-recall` to re-tune the deployment threshold's sensitivity floor.

---

## Project Structure

```
├── app/
│   └── dashboard.py            # Streamlit dashboard
├── src/                        # shared code — one implementation, used everywhere
│   ├── model.py                  # PCGClassifier architecture
│   ├── preprocessing.py          # audio cleaning + feature extraction
│   ├── inference.py              # normalization, inference, decision logic, Grad-CAM
│   ├── dataset.py                # PCGDataset (SpecAugment) for training
│   ├── train.py                  # reusable training/evaluation logic
│   └── sanity_check.py           # checkpoint/config verification
├── predict_cli.py              # command-line inference
├── train_cli.py                 # command-line training
├── tests/                      # 48 pytest unit tests
├── models/
│   ├── best_model.pt            # trained weights
│   └── test_results.json        # deployed threshold, norm stats, metrics
├── notebooks/                  # the full pipeline, phase by phase (01-07)
├── results/                    # saved evaluation artefacts
├── predictions/                # Grad-CAM outputs from predict_cli.py runs
├── .github/workflows/tests.yml # CI: runs the test suite on every push
└── requirements.txt
```

---

## Key Design Decisions

- **Group-aware, class-stratified splitting** (`StratifiedGroupKFold`) — prevents patient/recording leakage between train/val/test while keeping the abnormal rate consistent across splits. Naively random splitting would leak: overlapping 4-second windows and multiple recordings per patient mean adjacent windows can share near-identical content.
- **Train-only normalization** — `norm_mean`/`norm_std` are computed from the training split only and applied identically everywhere else (validation, test, dashboard, CLI), avoiding validation-set statistics leaking into the normalization constants.
- **Deployment threshold ≠ F1-optimal threshold** — see [above](#why-not-the-f1-optimal-threshold).
- **Grad-CAM hooks the last conv block**, not an earlier, less semantically meaningful layer — the difference between "explaining what the model actually learned" and "explaining a shallow intermediate feature that happens to have the same spatial shape."
- **A single shared `src/` package** — model architecture, preprocessing, and inference logic exist in exactly one place, imported by the dashboard, the CLIs, and (where relevant) the notebooks — not copy-pasted between them.

---

## Known Limitations

- The `signal_quality()` heuristic (crest factor) is a coarse, cheap first-pass filter — it can be fooled by some noise-dominated recordings, as observed during the Grad-CAM false-negative review. It's a sanity check, not a guarantee.
- Noise robustness is measured against **synthetic** noise injected at the spectrogram level, which approximates but doesn't perfectly replicate real-world acoustic interference.
- CirCor 2022 skews pediatric while PhysioNet 2016 is predominantly adult — the model's cross-dataset gap partly reflects genuine population differences, not purely a generalisation failure.
- Binary classification (normal/abnormal) only — doesn't distinguish murmur types or severity.

## Roadmap

- [ ] ONNX / TensorFlow Lite export for on-device/edge deployment
- [ ] Additional datasets to broaden population coverage
- [ ] Multi-class classification (murmur type, not just presence)
- [ ] Real-world noise recordings (not just synthetic) for robustness testing

---

## Acknowledgments

- **[PhysioNet/CinC Challenge 2016](https://physionet.org/content/challenge-2016/1.0.0/)** — Liu C, et al. *An open access database for the evaluation of heart sound algorithms.*
- **[CirCor DigiScope Dataset](https://physionet.org/content/circor-heart-sound/1.0.3/)** — Oliveira J, et al. *The CirCor DigiScope Dataset: From Murmur Detection to Murmur Classification.*
- **PhysioNet** — Goldberger AL, et al. *PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Physiologic Signals.*

Full citation details available on each dataset's PhysioNet page.

---

<div align="center">

Built as a research + portfolio project. Questions or suggestions? Open an issue.

</div>
