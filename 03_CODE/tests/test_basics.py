"""Plain-assert tests (pytest-compatible, or run: python tests/test_basics.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.data.har import downsample, load_har_splits  # noqa: E402
from src.quantum.qlstm_cell import QLSTMClassifier  # noqa: E402
from src.utils import resolve  # noqa: E402


def test_downsample_mean():
    X = np.arange(2 * 8 * 3, dtype=float).reshape(2, 8, 3)
    out = downsample(X, 4)
    assert out.shape == (2, 4, 3)
    assert np.allclose(out[0, 0], X[0, :2].mean(0))


def test_har_splits_shapes_and_leakage():
    sp = load_har_splits(resolve("../UCI HAR Dataset"), 16, 4)
    assert sp.X_train.shape == (5551, 16, 4) and sp.X_val.shape == (1801, 16, 4)
    assert not set(sp.s_train) & set(sp.s_val)
    assert sorted(set(sp.s_val)) == [1, 3, 15, 25, 27]          # same split as the old project
    assert abs(sp.X_train.mean()) < 1e-3 and abs(sp.X_train.std(axis=(0, 1)).mean() - 1) < 1e-2


def test_qlstm_forward_and_gradients():
    for enc in ("concat_linear", "paper"):
        m = QLSTMClassifier(4, 4, n_qubits=4, n_layers=1, encoding=enc)
        out = m(torch.randn(3, 5, 4))
        assert out.shape == (3, 6)
        out.sum().backward()
        g = m.cell.vqc["i"].weights.grad
        assert g is not None and g.abs().sum() > 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
