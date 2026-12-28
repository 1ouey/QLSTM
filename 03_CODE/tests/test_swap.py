"""Tests of the classical-swap control (pytest-compatible, or run: python tests/test_swap.py)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.models.factory import build_model, count_params  # noqa: E402
from src.utils import load_config  # noqa: E402


def make(n, t=16):
    cfg = load_config(ROOT / "configs" / "swap" / f"swap_T{t}_n{n}_lr0.01.yaml")
    torch.manual_seed(0)
    return build_model(cfg).double()


def test_sizes_and_live_weights():
    for n, qlstm in ((4, 100), (6, 144), (8, 188)):
        m = make(n)
        assert count_params(m) == qlstm - 4                          # 1 weight less per block
        m(torch.randn(8, 5, n, dtype=torch.float64)).square().sum().backward()
        assert all((p.grad.abs() > 1e-12).all() for p in m.parameters())


def test_formula_and_chain():
    b = make(4).cell.vqc["f"]
    z = torch.randn(3, 8, dtype=torch.float64)
    y, prev = b(z), 0
    for i in range(4):
        s = b.weights[0, i] * z[:, i] + b.weights[1, i] * z[:, 4 + i] + b.weights[2, i]
        prev = torch.tanh(s + (b.chain[i - 1] * prev if i else 0))
        assert torch.allclose(y[:, i], prev)
    z2 = z.clone()
    z2[:, 2] += 1                                                    # input 2 reaches slots 2 and 3 only
    changed = (b(z2) - y).abs().max(0).values > 1e-9
    assert changed.tolist() == [False, False, True, True]


def test_only_the_circuit_changes():
    q = load_config(ROOT / "configs" / "qlstm_final" / "qlstm_RT_T32_n8_lr0.01.yaml")
    s = load_config(ROOT / "configs" / "swap" / "swap_T32_n8_lr0.01.yaml")
    assert q["data"] == s["data"] and q["train"] == s["train"]
    assert {k for k in q["model"] if q["model"][k] != s["model"][k]} == {"simulator"}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
