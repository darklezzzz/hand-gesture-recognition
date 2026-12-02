"""Diagnostics: detect available compute back-ends (CUDA / MPS / CPU)."""

from __future__ import annotations

import platform
import sys

import torch


def get_device() -> torch.device:
    """Return the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def print_diagnostics() -> None:
    """Print a summary of system and PyTorch capabilities."""
    device = get_device()

    print("=" * 50)
    print("  Hand Gesture Recognition — Diagnostics")
    print("=" * 50)
    print(f"  Python      : {sys.version.split()[0]}")
    print(f"  Platform    : {platform.system()} {platform.machine()}")
    print(f"  PyTorch     : {torch.__version__}")

    # CUDA
    if torch.cuda.is_available():
        print(f"  CUDA        : {torch.version.cuda}")
        print(f"  GPU         : {torch.cuda.get_device_name(0)}")
    else:
        print("  CUDA        : not available")

    # MPS (Apple Silicon)
    mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    print(f"  MPS         : {'available' if mps_available else 'not available'}")

    print(f"  Device      : {device}")
    print("=" * 50)


def main() -> None:
    print_diagnostics()


if __name__ == "__main__":
    main()
