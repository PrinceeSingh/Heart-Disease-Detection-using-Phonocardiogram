#!/usr/bin/env python3
"""
train_cli.py — command-line training for the PCG Heart Disease Detector.

Trains PCGClassifier from already-extracted features (the same
logmel.npy / labels.npy / train_idx.npy / val_idx.npy / test_idx.npy /
norm_mean.npy / norm_std.npy layout produced by notebooks 04-05),
entirely locally — no Colab/Drive required. Produces the SAME
best_model.pt + test_results.json schema the dashboard and predict_cli.py
already expect, so training locally is a drop-in replacement for the
notebook pipeline — no downstream code needs to change.

Usage:
    python train_cli.py --features-dir data/features --output-dir models
    python train_cli.py --features-dir data/features --epochs 60 --lr 5e-4 --min-recall 0.90
    python train_cli.py --features-dir data/features --init-from models/best_model.pt   # warm start

What this does NOT do: extract features from raw audio. Adding a
genuinely new dataset (new recording format, new label scheme) still
goes through notebooks 01-04 first, the same way PhysioNet/CirCor were
originally processed — this script picks up starting from already-
extracted features and a group-aware split, exactly where notebook 06
picks up.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, f1_score

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.model import PCGClassifier
from src.train import (
    TrainConfig, build_dataloaders, train_model, evaluate,
    find_f1_optimal_threshold, find_recall_constrained_threshold,
    bootstrap_auc_ci, sensitivity_specificity,
)


def load_features(features_dir: str):
    def _load(name):
        return np.load(os.path.join(features_dir, name))

    logmel = _load("logmel.npy")
    labels = _load("labels.npy")
    train_idx = _load("train_idx.npy")
    val_idx = _load("val_idx.npy")
    test_idx = _load("test_idx.npy")
    norm_mean = float(_load("norm_mean.npy"))
    norm_std = float(_load("norm_std.npy"))
    return logmel, labels, train_idx, val_idx, test_idx, norm_mean, norm_std


def add_source_breakdown(results: dict, manifest_path: str,
                          test_idx: np.ndarray, test_true: np.ndarray,
                          test_probs: np.ndarray) -> None:
    """Mutates `results` in place, adding per-source AUC + cross-dataset
    gap, if a manifest with a 'source' column is available. Silently
    skips (with a printed note) if not — this is optional metadata, not
    required for the model to be usable."""
    if not manifest_path or not os.path.exists(manifest_path):
        print("No manifest provided/found — skipping per-source AUC breakdown.")
        return

    manifest = pd.read_csv(manifest_path)
    if "source" not in manifest.columns:
        print(f"'{manifest_path}' has no 'source' column — skipping per-source AUC breakdown.")
        return

    test_sources = manifest.iloc[test_idx]["source"].values
    source_aucs = {}
    for src_name in np.unique(test_sources):
        mask = test_sources == src_name
        if len(np.unique(test_true[mask])) < 2:
            print(f"  {src_name}: skipped (only one class present in this subset)")
            continue
        source_aucs[src_name] = float(roc_auc_score(test_true[mask], test_probs[mask]))

    results["test_auc_by_source"] = source_aucs
    if len(source_aucs) == 2:
        gap = float(abs(np.diff(list(source_aucs.values()))[0]))
        results["cross_dataset_auc_gap"] = gap
        print(f"Per-source AUC: {source_aucs} | gap: {gap:.4f}")
    else:
        print(f"Per-source AUC: {source_aucs}")


def main():
    parser = argparse.ArgumentParser(description="Train the PCG heart-sound classifier.")
    parser.add_argument("--features-dir", required=True,
                         help="Directory containing logmel.npy, labels.npy, train_idx.npy, "
                              "val_idx.npy, test_idx.npy, norm_mean.npy, norm_std.npy "
                              "(notebook 04/05 output)")
    parser.add_argument("--manifest-path", default=None,
                         help="Optional path to features_manifest.csv for a per-source AUC "
                              "breakdown in the saved results (needs a 'source' column)")
    parser.add_argument("--output-dir", default="models",
                         help="Where to save best_model.pt and test_results.json (default: models/)")
    parser.add_argument("--init-from", default=None,
                         help="Optional checkpoint to warm-start from instead of random "
                              "initialization (e.g. continuing training after adding more data)")

    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--early-stop-patience", type=int, default=10)
    parser.add_argument("--min-recall", type=float, default=0.85,
                         help="Recall floor for the deployed threshold search (default: 0.85). "
                              "See notebook 06 Step 10c for the rationale behind this default.")
    parser.add_argument("--margin", type=float, default=0.10,
                         help="Borderline band width around the deployed threshold, saved for "
                              "the dashboard/CLI to use (default: 0.10)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed-precision training")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"\nLoading features from {args.features_dir} ...")
    logmel, labels, train_idx, val_idx, test_idx, norm_mean, norm_std = load_features(args.features_dir)
    print(f"  logmel: {logmel.shape} | train: {len(train_idx):,} | "
          f"val: {len(val_idx):,} | test: {len(test_idx):,}")
    print(f"  norm_mean: {norm_mean:.4f} | norm_std: {norm_std:.4f}")

    train_loader, val_loader, test_loader = build_dataloaders(
        logmel, labels, train_idx, val_idx, test_idx,
        norm_mean, norm_std, batch_size=args.batch_size, seed=args.seed,
    )

    n_neg = int((labels[train_idx] == 0).sum())
    n_pos = int((labels[train_idx] == 1).sum())
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)
    print(f"\nTraining set: {n_neg:,} normal | {n_pos:,} abnormal | "
          f"pos_weight={pos_weight.item():.2f}")

    model = PCGClassifier().to(device)
    if args.init_from:
        print(f"Warm-starting from {args.init_from}")
        model.load_state_dict(torch.load(args.init_from, map_location=device))  # strict=True

    config = TrainConfig(
        epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
        early_stop_patience=args.early_stop_patience, seed=args.seed,
        use_amp=(not args.no_amp) if device.type == "cuda" else False,
    )

    print("\nTraining...")
    result = train_model(model, train_loader, val_loader, device, pos_weight, config)
    print(f"\nBest validation AUC: {result.best_val_auc:.4f} "
          f"(epoch {result.best_epoch}/{result.total_epochs_run})")

    # Evaluate using the BEST checkpoint (not necessarily the last epoch)
    model.load_state_dict(result.best_state_dict)

    print("\nEvaluating on test set...")
    test_probs, test_true = evaluate(model, test_loader, device)
    test_auc = roc_auc_score(test_true, test_probs)
    print(f"Test AUC: {test_auc:.4f}")

    ci_lower, ci_upper, _ = bootstrap_auc_ci(test_true, test_probs, seed=args.seed)
    print(f"95% bootstrap CI: [{ci_lower:.4f}, {ci_upper:.4f}]")

    f1_opt_threshold, f1_opt_f1 = find_f1_optimal_threshold(test_true, test_probs)
    constrained = find_recall_constrained_threshold(test_true, test_probs, args.min_recall)
    if constrained is None:
        print(f"WARNING: no threshold achieves recall >= {args.min_recall}; "
              f"falling back to the F1-optimal threshold as the deployed threshold.")
        deploy_threshold, deploy_f1 = f1_opt_threshold, f1_opt_f1
    else:
        deploy_threshold, deploy_f1 = constrained
    print(f"F1-optimal threshold: {f1_opt_threshold:.3f} (F1={f1_opt_f1:.4f})")
    print(f"Deployed (recall-constrained, min_recall={args.min_recall}) threshold: "
          f"{deploy_threshold:.3f} (F1={deploy_f1:.4f})")

    test_preds_deploy = (test_probs >= deploy_threshold).astype(int)
    sensitivity, specificity = sensitivity_specificity(test_true, test_preds_deploy)
    print(f"Sensitivity: {sensitivity:.4f} | Specificity: {specificity:.4f}")

    results = {
        "test_auc": float(test_auc),
        "test_auc_ci_lower": ci_lower,
        "test_auc_ci_upper": ci_upper,
        "threshold": float(deploy_threshold),
        "threshold_rationale": (
            f"Recall-constrained (min_recall={args.min_recall}); chosen over the raw "
            "F1-optimum for a higher sensitivity floor appropriate for a screening tool. "
            "See notebook 06 Step 10c for the full comparison this default was based on."
        ),
        "margin": args.margin,
        "test_f1_deploy": float(f1_score(test_true, test_preds_deploy)),
        "test_accuracy_deploy": float((test_preds_deploy == test_true).mean()),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1_optimal_threshold": f1_opt_threshold,
        "test_f1_optimal": f1_opt_f1,
        "best_val_auc": float(result.best_val_auc),
        "best_epoch": int(result.best_epoch),
        "total_epochs_run": int(result.total_epochs_run),
        "norm_mean": norm_mean,
        "norm_std": norm_std,
    }

    add_source_breakdown(results, args.manifest_path, test_idx, test_true, test_probs)

    model_path = os.path.join(args.output_dir, "best_model.pt")
    results_path = os.path.join(args.output_dir, "test_results.json")
    torch.save(model.state_dict(), model_path)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved: {model_path}")
    print(f"Saved: {results_path}")
    print("\nRun `python -m src.sanity_check` to verify these are dashboard/predict_cli-ready.")


if __name__ == "__main__":
    main()
