"""
src/model.py — the trained model architecture, in exactly one place.

Why this file exists: before this refactor, `PCGClassifier` was defined
separately in `dashboard.py` and in notebook 06, and they drifted out of
sync (the notebook moved to a Sequential(Linear, Tanh, Linear) attention
head + a separate freq_collapse module; the dashboard still had a plain
Linear attention head + a MaxPool baked into `self.cnn`). That mismatch
meant `best_model.pt` would raise `RuntimeError` on `load_state_dict` in
the dashboard even though it loaded fine in the notebook that trained it.

Import this class everywhere the model is needed — dashboard, sanity
check, any future training script — instead of redefining it, and this
entire category of bug becomes structurally impossible.
"""

import torch
import torch.nn as nn


class PCGClassifier(nn.Module):
    """
    CNN-BiLSTM with additive (Bahdanau-style) attention for binary
    normal/abnormal classification of 4-second PCG log-mel spectrogram
    windows (64 mel bands x 251 time frames).

    Architecture:
      1. 3-block CNN (1->32->64->128 channels), each block:
         Conv2d(3x3, padding=1) -> BatchNorm2d -> ReLU
         (first two blocks additionally: MaxPool2d(2,2) -> Dropout2d)
      2. freq_collapse: MaxPool2d over the remaining mel-band axis only,
         collapsing (128, n_mels/4, n_frames/4) -> (128, 1, n_frames/4).
         Kept as a separate module (not fused into `self.cnn`) so that
         `model.cnn[-1]` (or `model.cnn[12]`) unambiguously means "the
         last conv block's output, before any further pooling" — this is
         also the correct Grad-CAM hook target (see src/inference.py).
      3. BiLSTM (2 layers, hidden=64, bidirectional -> 128-dim output)
         over the resulting time sequence.
      4. Additive attention pooling over time: a small MLP scores each
         timestep, softmax over time, weighted sum -> single 128-dim
         vector per window.
      5. Classifier head (128 -> 64 -> 1) producing a single logit.
    """

    def __init__(self, n_mels: int = 64, n_frames: int = 251,
                 cnn_dropout: float = 0.2, lstm_dropout: float = 0.4,
                 fc_dropout: float = 0.4):
        super().__init__()
        self.n_mels = n_mels
        self.n_frames = n_frames

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(cnn_dropout),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(cnn_dropout),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            # NOTE: no MaxPool here — see freq_collapse below. This also
            # makes model.cnn[12] (the ReLU above) the correct Grad-CAM
            # hook: last conv block's output, 128 channels, spatial shape
            # (n_mels/4, n_frames/4) — not yet frequency-collapsed.
        )

        freq_after_2_pools = n_mels // 4
        self.freq_collapse = nn.MaxPool2d((freq_after_2_pools, 1))

        self.lstm = nn.LSTM(
            input_size=128, hidden_size=64,
            num_layers=2, batch_first=True,
            bidirectional=True, dropout=lstm_dropout,
        )

        self.attention = nn.Sequential(
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        self.classifier = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(fc_dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, n_mels, n_frames) normalized log-mel spectrograms.
        Returns: (B,) raw logits — apply torch.sigmoid() for probabilities."""
        x = self.cnn(x)                              # (B, 128, n_mels/4, n_frames/4)
        x = self.freq_collapse(x)                     # (B, 128, 1, n_frames/4)
        x = x.squeeze(2).permute(0, 2, 1)               # (B, T, 128)

        x, _ = self.lstm(x)                             # (B, T, 128)

        attn_weights = torch.softmax(self.attention(x), dim=1)   # (B, T, 1)
        x = (x * attn_weights).sum(dim=1)                          # (B, 128)

        return self.classifier(x).squeeze(1)             # (B,)


def load_trained_model(model_path: str, device: torch.device | str = "cpu") -> PCGClassifier:
    """
    Loads a PCGClassifier from a saved state_dict and puts it in eval mode.

    Uses strict=True (the default) deliberately: if the checkpoint at
    `model_path` doesn't match this architecture exactly, this raises a
    clear RuntimeError naming the missing/unexpected keys, rather than
    silently loading a partially-initialized model (which is what
    `strict=False` would do — never use that as a workaround here).
    """
    model = PCGClassifier().to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model
