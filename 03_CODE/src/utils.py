"""Small shared helpers: seeding, config loading, paths."""
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

CODE_ROOT = Path(__file__).resolve().parent.parent  # .../03_CODE


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_config(path) -> dict:
    """Read a YAML config file into a dict."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(path) -> Path:
    """Resolve a path relative to 03_CODE unless it is absolute."""
    p = Path(path)
    return p if p.is_absolute() else (CODE_ROOT / p).resolve()


def get_device(name: str = "cpu") -> torch.device:
    """'cpu', 'cuda' (or 'cuda:N') or 'auto' (cuda if available, else cpu)."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but torch.cuda.is_available() is False "
                           "(install a CUDA build of PyTorch and check the NVIDIA driver)")
    return torch.device(name)


def setup_runtime(threads: int = 1, deterministic: bool = True, device: str = "cpu") -> dict:
    """Fix CPU threads, determinism flags and device; return the settings for logging."""
    dev = get_device(device)
    if dev.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # needed for deterministic cuBLAS
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:  # already set / parallel work already started
        pass
    torch.use_deterministic_algorithms(deterministic)
    info = {"threads": torch.get_num_threads(), "deterministic": deterministic,
            "torch": torch.__version__, "device": str(dev)}
    if dev.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(dev)
    return info


def sync(device) -> None:
    """Wait for queued GPU work so wall-clock timings are correct (no-op on CPU)."""
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
