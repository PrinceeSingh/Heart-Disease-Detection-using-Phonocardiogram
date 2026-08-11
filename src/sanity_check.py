"""
src/sanity_check.py — verifies a model checkpoint + results config are
compatible with this codebase, BEFORE anything tries to actually run the
dashboard against them.

Run from the project root:
    python -m src.sanity_check

Or import and call from other code / a test suite:
    from src.sanity_check import run_all_checks
    run_all_checks(model_path, config_path)
"""

import json
import os
import sys

import torch

from .model import PCGClassifier

REQUIRED_CONFIG_KEYS = ["threshold", "norm_mean", "norm_std", "test_auc"]


def check_model(model_path: str) -> tuple[bool, str]:
    """Returns (ok, message)."""
    if not os.path.exists(model_path):
        return False, f"not found at {model_path}"
    try:
        model = PCGClassifier()
        state_dict = torch.load(model_path, map_location="cpu")
        model.load_state_dict(state_dict)  # strict=True — raises on any mismatch
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())
        return True, f"strict load OK, {n_params:,} params"
    except Exception as e:
        return False, (
            f"{e}\n"
            "    This means best_model.pt was saved from a DIFFERENT "
            "architecture than src/model.py currently defines (e.g. an "
            "older training run before the Sequential attention + "
            "separate freq_collapse fix). Re-export best_model.pt from "
            "your latest notebook 06 run, or check which architecture "
            "version actually produced this checkpoint."
        )


def check_config(config_path: str) -> tuple[bool, str, dict]:
    """Returns (ok, message, config_dict)."""
    if not os.path.exists(config_path):
        return False, f"not found at {config_path}", {}
    with open(config_path) as f:
        config = json.load(f)
    missing = [k for k in REQUIRED_CONFIG_KEYS if k not in config]
    if missing:
        return False, f"missing required key(s): {missing}", config
    return True, "all required keys present", config


def run_all_checks(model_path: str, config_path: str) -> bool:
    """Runs all checks, prints a report, and returns True iff everything passed."""
    all_ok = True

    print("[1/2] Checking model checkpoint")
    ok, msg = check_model(model_path)
    print(f"  models/best_model.pt: {'OK' if ok else 'FAILED'} — {msg}")
    all_ok &= ok

    print("\n[2/2] Checking results config")
    ok, msg, config = check_config(config_path)
    print(f"  test_results.json: {'OK' if ok else 'FAILED'} — {msg}")
    all_ok &= ok

    if config:
        for key in REQUIRED_CONFIG_KEYS:
            if key in config:
                print(f"    {key:<12}: {config[key]}")

    print("\n" + "=" * 60)
    if all_ok:
        print("✅ All checks passed — safe to run: streamlit run app/dashboard.py")
    else:
        print("❌ One or more checks failed — fix the above before running the dashboard.")
    return all_ok


if __name__ == "__main__":
    # Assumes this is invoked as `python -m src.sanity_check` from the
    # project root, so relative paths resolve against the current
    # working directory (project root), matching dashboard.py's layout.
    _model_path = os.path.join("models", "best_model.pt")
    _config_path = os.path.join("models", "test_results.json")
    success = run_all_checks(_model_path, _config_path)
    sys.exit(0 if success else 1)
