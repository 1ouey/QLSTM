"""Small shared helpers: seeding, config loading, paths."""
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
