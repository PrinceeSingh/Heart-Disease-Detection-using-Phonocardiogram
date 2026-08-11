"""
src/dataset.py — the training Dataset (with SpecAugment), in exactly one
place. Moved out of notebook 06 so it's importable by both the notebook
(if still used interactively) and train_cli.py / src/train.py.
"""

import numpy as np
import torch
from torch.utils.data import Dataset

from .inference import normalize


class PCGDataset(Dataset):
    """
    Wraps a (N, n_mels, n_frames) log-mel array + (N,) binary labels for
    PyTorch training.

    Applies optional SpecAugment (frequency/time masking) when
    augment=True, then z-score normalizes using train-only
    norm_mean/norm_std via src.inference.normalize — the SAME
    normalization function used everywhere else in this project
    (dashboard, predict_cli, batched evaluation), so there's no risk of
    a training-only normalization formula drifting out of sync with the
    one used at inference time.
    """

    def __init__(self, features: np.ndarray, labels: np.ndarray,
                 norm_mean: float, norm_std: float,
                 augment: bool = False,
                 freq_mask_param: int = 8, time_mask_param: int = 30):
        # Add channel dimension: (N, n_mels, n_frames) -> (N, 1, n_mels, n_frames)
        self.X = torch.tensor(features, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(labels, dtype=torch.float32)
        self.augment = augment
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.norm_mean = norm_mean
        self.norm_std = norm_std

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx):
        x = self.X[idx]
        if self.augment:
            x = self._spec_augment(x)
        x = normalize(x, self.norm_mean, self.norm_std)
        return x, self.y[idx]

    def _spec_augment(self, x: torch.Tensor) -> torch.Tensor:
        """
        SpecAugment: randomly mask frequency bands and time frames.

        Frequency masking: blanks up to `freq_mask_param` consecutive mel
        bands — simulates spectral attenuation from poor stethoscope-skin
        contact or body fat.

        Time masking: blanks up to `time_mask_param` consecutive frames —
        simulates brief movement artifacts or stethoscope repositioning.

        Masked values are replaced with the window's own mean (not zero)
        to avoid introducing an artificial zero-energy region the model
        might learn to key on as a spurious feature.
        """
        x = x.clone()
        _, n_mels, n_frames = x.shape

        f = np.random.randint(0, self.freq_mask_param)
        f0 = np.random.randint(0, max(1, n_mels - f))
        x[:, f0:f0 + f, :] = x.mean()

        t = np.random.randint(0, self.time_mask_param)
        t0 = np.random.randint(0, max(1, n_frames - t))
        x[:, :, t0:t0 + t] = x.mean()

        return x
