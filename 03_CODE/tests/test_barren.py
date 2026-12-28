"""python tests/test_barren.py : the gradients of the barren plateau study are those of the PennyLane circuit."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from barren_plateaus import draw, gradients  # noqa: E402
from src.quantum.circuits import build_circuit  # noqa: E402


def test_gradients_match_pennylane():
    for n, layers, start in ((2, 1, "uniform"), (4, 2, "ours"), (4, 4, "uniform")):
        w, a = draw(n, layers, start, 3, torch.Generator().manual_seed(1))
        circuit = build_circuit(n, layers, encoding="paper", rot_order="rz_ry", memory_axis="RX", final_rotation=True)
        for qubit in (0, n - 1):
            ours = gradients(w, a, qubit)
            for k in range(3):
                v = w[:, k].clone().requires_grad_()
                theirs = torch.autograd.grad(circuit(a[0, k], v)[qubit], v)[0]
                assert torch.allclose(ours[:, k], theirs, atol=1e-10)


def test_gradient_matches_parameter_shift():
    from src.quantum.statevector import _tables, simulate
    w, a = draw(6, 2, "uniform", 4, torch.Generator().manual_seed(2))
    order, signs = _tables(6, "chain")
    values = []
    for shift in (np.pi / 2, -np.pi / 2):
        v = w.clone()
        v[0, :, 0, 0] += shift
        values.append(simulate(a, v, order, signs, final_rotation=True)[0, :, 5])
    assert torch.allclose(gradients(w, a, 5)[0, :, 0, 0], (values[0] - values[1]) / 2, atol=1e-10)


def test_loss_gradient_matches_finite_difference():
    import loss_gradients as lg
    from src.models.factory import build_model
    for name in lg.MODELS:
        torch.manual_seed(3)
        model = build_model(lg.config(name, 4, 6)).double()
        x, y = torch.randn(5, 6, 4, dtype=torch.float64), torch.randint(0, 6, (5,))
        g = lg.gradients(model, x, y)[0][0, 0, 0, 0]
        weight = next(p for k, p in model.named_parameters() if k.endswith("weights"))
        values = []
        for shift in (1e-5, -2e-5):
            with torch.no_grad():
                weight[0, 0, 0] += shift
                values.append(torch.nn.functional.cross_entropy(model(x), y).item())
        assert abs(g - (values[0] - values[1]) / 2e-5) < 1e-7


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok  ", name)
