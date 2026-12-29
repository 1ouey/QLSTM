"""python tests/test_noise.py : the noisy circuits of the noise study are those of PennyLane's density-matrix simulator."""
import sys
from pathlib import Path

import numpy as np
import pennylane as qml
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from loss_gradients import MODELS, config  # noqa: E402
from noise_study import measure, observables, run  # noqa: E402
from src.models.factory import build_model  # noqa: E402


def pennylane(w, a, r):
    n = w.shape[1]
    dev = qml.device("default.mixed", wires=n)
    pauli = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    keep = 1 - 4 * r / 3
    kraus = [np.sqrt(keep * (i == j == 0) + (1 - keep) / 16) * np.kron(pauli[i], pauli[j]) for i in range(4) for j in range(4)]

    @qml.qnode(dev)
    def circuit():
        for layer in range(len(w)):
            for q in range(n):
                if layer == 0:
                    qml.RY(a[q], wires=q)
                    qml.RX(a[n + q], wires=q)
                qml.RZ(w[layer, q, 1], wires=q)
                qml.RY(w[layer, q, 0], wires=q)
                qml.DepolarizingChannel(1.5 * r / 10, wires=q)       # average error rate r/10
            if layer < len(w) - 1:
                for q in range(n - 1):
                    qml.CNOT(wires=[q, q + 1])
                    qml.QubitChannel(kraus, wires=[q, q + 1])
        return [qml.expval(qml.PauliZ(q)) for q in range(n)]
    return np.array(circuit())


def test_noisy_circuit_matches_pennylane():
    rng = np.random.default_rng(0)
    for n, r in ((2, 0.03), (4, 0.0), (4, 0.02)):
        w, a = rng.normal(size=(3, n, 2)), rng.uniform(-1, 1, (3, 2 * n))
        ours = measure(observables(w, r), a)
        for k in range(3):
            assert np.allclose(ours[k], pennylane(w, a[k], r), atol=1e-10)


def test_without_noise_it_is_the_model():
    for name in MODELS:
        for n in (4, 6):
            torch.manual_seed(1)
            model, x = build_model(config(name, n, 5)).double(), torch.randn(7, 5, n, dtype=torch.float64)
            assert np.allclose(run(model, x.numpy(), ("none", 0, 0, 0))[0], model(x).detach().numpy(), atol=1e-8)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok  ", name)
