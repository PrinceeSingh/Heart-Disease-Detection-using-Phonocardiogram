"""
src/train.py — reusable training/evaluation logic for PCGClassifier.

This is the same training procedure as notebook 06 (Phases 7-8), factored
into importable, testable functions instead of being tied to a Colab
notebook. train_cli.py (project root) is a thin argparse wrapper around
this module — the core logic lives here so it's testable without
spawning a subprocess, and reusable from anywhere: a notebook, a script,
a future experiment runner.

No function in this module touches the filesystem for model/results
persistence — training returns a TrainResult with the best state_dict in
memory, and it's the caller's job to decide whether/where to save it.
This keeps the core logic easy to unit test.
"""

import random
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score, f1_score, confusion_matrix, precision_recall_curve,
)

from .dataset import PCGDataset


# ── reproducibility ──────────────────────────────────────────────────
def set_seed(seed: int) -> None:
    """Seeds python's random, numpy, and torch (CPU + CUDA) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ── data loading ──────────────────────────────────────────────────────
def build_dataloaders(logmel: np.ndarray, labels: np.ndarray,
                       train_idx: np.ndarray, val_idx: np.ndarray, test_idx: np.ndarray,
                       norm_mean: float, norm_std: float,
                       batch_size: int = 64, seed: int = 42, num_workers: int = 2):
    """Builds train (augmented, seeded, shuffled) / val / test DataLoaders
    from the full feature array and a group-aware split's indices."""
    train_ds = PCGDataset(logmel[train_idx], labels[train_idx],
                           norm_mean, norm_std, augment=True)
    val_ds = PCGDataset(logmel[val_idx], labels[val_idx],
                         norm_mean, norm_std, augment=False)
    test_ds = PCGDataset(logmel[test_idx], labels[test_idx],
                          norm_mean, norm_std, augment=False)

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=True,
                               worker_init_fn=_seed_worker, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader, test_loader


# ── training ──────────────────────────────────────────────────────────
@dataclass
class TrainConfig:
    epochs: int = 40
    lr: float = 1e-3
    weight_decay: float = 1e-4
    early_stop_patience: int = 10
    scheduler_patience: int = 4
    seed: int = 42
    use_amp: Optional[bool] = None   # None = auto (True iff CUDA available)


@dataclass
class TrainResult:
    history: dict
    best_val_auc: float
    best_epoch: int
    total_epochs_run: int
    best_state_dict: dict


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                 device: torch.device, pos_weight: torch.Tensor,
                 config: TrainConfig = TrainConfig()) -> TrainResult:
    """
    Trains `model` (in place) with early stopping on validation AUC.
    Returns a TrainResult holding the BEST epoch's state_dict (not
    necessarily the final epoch's) — load it back into `model` before
    evaluating, exactly as notebook 06 does.
    """
    set_seed(config.seed)
    use_amp = config.use_amp if config.use_amp is not None else (device.type == "cuda")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr,
                                   weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=config.scheduler_patience,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {"train_loss": [], "val_loss": [], "val_auc": [], "val_f1": []}
    best_val_auc = 0.0
    best_epoch = 0
    best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    patience_counter = 0
    epoch = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(xb), yb)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * len(yb)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        val_probs, val_true = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                logits = model(xb)
                # Use the SAME pos_weight-weighted criterion as training —
                # a plain unweighted BCE here would make val_loss not
                # comparable to train_loss and diverge from what notebook
                # 06 actually computes.
                val_loss += criterion(logits, yb).item() * len(yb)
                probs = torch.sigmoid(logits).cpu().numpy()
                val_probs.extend(probs)
                val_true.extend(yb.cpu().numpy())
        val_loss /= len(val_loader.dataset)
        val_probs = np.array(val_probs)
        val_true = np.array(val_true)
        val_preds = (val_probs >= 0.5).astype(int)
        val_auc = roc_auc_score(val_true, val_probs)
        val_f1 = f1_score(val_true, val_preds)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)
        history["val_f1"].append(val_f1)

        scheduler.step(val_auc)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            patience_counter = 0
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if patience_counter >= config.early_stop_patience:
            break

    return TrainResult(
        history=history, best_val_auc=best_val_auc, best_epoch=best_epoch,
        total_epochs_run=epoch, best_state_dict=best_state_dict,
    )


# ── evaluation ────────────────────────────────────────────────────────
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    """Runs inference over `loader`. Returns (probs, true_labels) as
    NumPy arrays, aligned to the loader's iteration order."""
    model.eval()
    all_probs, all_true = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            probs = torch.sigmoid(model(xb)).cpu().numpy()
            all_probs.extend(probs)
            all_true.extend(yb.numpy())
    return np.array(all_probs), np.array(all_true)


def find_f1_optimal_threshold(y_true, y_probs):
    """Returns (threshold, f1) maximising F1 over the precision-recall curve."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_probs)
    f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
    best_idx = int(np.argmax(f1_scores[:-1]))
    return float(thresholds[best_idx]), float(f1_scores[best_idx])


def find_recall_constrained_threshold(y_true, y_probs, min_recall: float = 0.85):
    """
    Returns (threshold, f1) for the threshold that maximises precision
    subject to recall >= min_recall, or None if no threshold achieves
    that recall floor (lower min_recall and retry).
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_probs)
    f1_scores = 2 * precision * recall / (precision + recall + 1e-8)

    eligible = recall[:-1] >= min_recall
    if not eligible.any():
        return None
    eligible_idx = np.where(eligible)[0]
    best_idx = eligible_idx[np.argmax(precision[:-1][eligible_idx])]
    return float(thresholds[best_idx]), float(f1_scores[best_idx])


def bootstrap_auc_ci(y_true, y_probs, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 42):
    """Bootstrap confidence interval for AUC. Returns (lower, upper, all_aucs)."""
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true)
    y_probs = np.asarray(y_probs)
    n = len(y_true)

    aucs = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue   # skip resamples with only one class present
        aucs.append(roc_auc_score(y_true[idx], y_probs[idx]))
    aucs = np.array(aucs)

    lower = float(np.percentile(aucs, (1 - ci) / 2 * 100))
    upper = float(np.percentile(aucs, (1 + ci) / 2 * 100))
    return lower, upper, aucs


def sensitivity_specificity(y_true, y_pred):
    """Returns (sensitivity, specificity) derived from the confusion
    matrix — NOT precision/NPV (see notebook 06's Revision Notes for why
    that distinction mattered)."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    return float(sensitivity), float(specificity)
