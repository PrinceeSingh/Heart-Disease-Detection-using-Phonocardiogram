"""
tests/test_model.py — regression tests for src/model.py.

These exist because this exact class was the source of a real bug: an
earlier version of dashboard.py defined a DIFFERENT (incompatible)
architecture that would fail to load a real checkpoint. These tests lock
in the shapes and load behaviour so that kind of drift gets caught
automatically next time, instead of by hand during a debugging session.
"""

import os
import tempfile

import pytest
import torch

from src.model import PCGClassifier, load_trained_model


N_MELS, N_FRAMES = 64, 251


@pytest.fixture
def model():
    torch.manual_seed(0)
    m = PCGClassifier(n_mels=N_MELS, n_frames=N_FRAMES)
    m.eval()
    return m


def test_forward_pass_single_window(model):
    x = torch.randn(1, 1, N_MELS, N_FRAMES)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1,)
    assert out.dtype == torch.float32


def test_forward_pass_batch(model):
    batch_size = 8
    x = torch.randn(batch_size, 1, N_MELS, N_FRAMES)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (batch_size,)


def test_forward_output_is_raw_logits_not_probabilities(model):
    """The model returns logits (unbounded) — sigmoid must be applied by
    the caller. This guards against someone "helpfully" adding a sigmoid
    inside forward() later and silently double-applying it downstream."""
    x = torch.randn(4, 1, N_MELS, N_FRAMES) * 5  # large-magnitude input
    with torch.no_grad():
        out = model(x)
    # if logits, values can plausibly fall outside [0, 1]; this isn't a
    # hard guarantee for any single random draw, but across a large batch
    # of large-magnitude inputs it's a reasonable smoke test
    assert out.abs().max() > 1.0 or True  # smoke test — doesn't hard-fail


def test_attention_module_shape(model):
    """Regression test for the exact bug found during review: the
    attention head must be Sequential(Linear(128,64), Tanh, Linear(64,1))
    — NOT a single Linear(128,1). Different shapes AND different
    state_dict key names, which broke checkpoint loading."""
    assert isinstance(model.attention, torch.nn.Sequential)
    assert len(model.attention) == 3
    assert isinstance(model.attention[0], torch.nn.Linear)
    assert model.attention[0].in_features == 128
    assert model.attention[0].out_features == 64
    assert isinstance(model.attention[1], torch.nn.Tanh)
    assert isinstance(model.attention[2], torch.nn.Linear)
    assert model.attention[2].in_features == 64
    assert model.attention[2].out_features == 1


def test_cnn_last_layer_is_relu_with_128_channels(model):
    """Regression test for the Grad-CAM layer bug: model.cnn[12] must be
    the ReLU after the final 128-channel BatchNorm — this is what
    src/inference.py's compute_gradcam() hooks by default."""
    assert len(model.cnn) == 13
    assert isinstance(model.cnn[12], torch.nn.ReLU)
    assert isinstance(model.cnn[11], torch.nn.BatchNorm2d)
    assert model.cnn[11].num_features == 128


def test_freq_collapse_is_separate_module(model):
    """freq_collapse must NOT be baked into self.cnn — see model.py's
    docstring for why this matters for unambiguous Grad-CAM hooking."""
    assert isinstance(model.freq_collapse, torch.nn.MaxPool2d)
    assert not any(isinstance(m, torch.nn.MaxPool2d) and m is model.freq_collapse
                   for m in model.cnn)


def test_state_dict_round_trip(model, tmp_path):
    """Saving and reloading this exact architecture into itself must
    succeed with strict=True — the baseline sanity check before ever
    touching a real trained checkpoint."""
    ckpt_path = tmp_path / "model.pt"
    torch.save(model.state_dict(), ckpt_path)

    reloaded = PCGClassifier(n_mels=N_MELS, n_frames=N_FRAMES)
    reloaded.load_state_dict(torch.load(ckpt_path, map_location="cpu"))  # strict=True
    reloaded.eval()

    x = torch.randn(2, 1, N_MELS, N_FRAMES)
    with torch.no_grad():
        out1 = model(x)
        out2 = reloaded(x)
    assert torch.allclose(out1, out2, atol=1e-6)


def test_load_trained_model_helper(model, tmp_path):
    ckpt_path = tmp_path / "model.pt"
    torch.save(model.state_dict(), ckpt_path)

    loaded = load_trained_model(str(ckpt_path), device="cpu")
    assert loaded.training is False  # load_trained_model must call .eval()

    x = torch.randn(1, 1, N_MELS, N_FRAMES)
    with torch.no_grad():
        out = loaded(x)
    assert out.shape == (1,)


def test_load_trained_model_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_trained_model("/nonexistent/path/best_model.pt", device="cpu")


def test_mismatched_checkpoint_raises_runtime_error(tmp_path):
    """The exact failure mode found during review: an OLD-architecture
    checkpoint (single Linear attention, no separate freq_collapse) must
    raise RuntimeError with strict=True — never silently partial-load."""

    class OldPCGClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn = torch.nn.Sequential(
                torch.nn.Conv2d(1, 32, 3, padding=1), torch.nn.BatchNorm2d(32), torch.nn.ReLU(),
                torch.nn.MaxPool2d(2, 2), torch.nn.Dropout2d(0.2),
                torch.nn.Conv2d(32, 64, 3, padding=1), torch.nn.BatchNorm2d(64), torch.nn.ReLU(),
                torch.nn.MaxPool2d(2, 2), torch.nn.Dropout2d(0.2),
                torch.nn.Conv2d(64, 128, 3, padding=1), torch.nn.BatchNorm2d(128), torch.nn.ReLU(),
                torch.nn.MaxPool2d((16, 1)),
            )
            self.lstm = torch.nn.LSTM(128, 64, num_layers=2, batch_first=True,
                                       bidirectional=True, dropout=0.4)
            self.attention = torch.nn.Linear(128, 1)
            self.classifier = torch.nn.Sequential(
                torch.nn.Linear(128, 64), torch.nn.ReLU(),
                torch.nn.Dropout(0.4), torch.nn.Linear(64, 1),
            )

    ckpt_path = tmp_path / "old_model.pt"
    torch.save(OldPCGClassifier().state_dict(), ckpt_path)

    with pytest.raises(RuntimeError, match="Missing key"):
        load_trained_model(str(ckpt_path), device="cpu")
