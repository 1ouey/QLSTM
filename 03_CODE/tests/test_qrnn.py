"""Tests of the handout and improved QRNN (pytest-compatible, or run: python tests/test_qrnn.py)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pennylane as qml  # noqa: E402
import torch  # noqa: E402

from src.models.factory import build_model, count_params  # noqa: E402
from src.utils import load_config  # noqa: E402


def make(name, n=4, seed=0, **overrides):
    cfg = load_config(ROOT / "configs" / "qrnn" / f"qrnn_{name}_T16_n{n}_lr0.01.yaml")
    cfg["model"].update(overrides)
    torch.manual_seed(seed)
    return build_model(cfg).double()


def data(n=4, steps=5):
    torch.manual_seed(1)
    return torch.randn(8, steps, n, dtype=torch.float64)


def listing_step(x_t, h_prev, theta):
    """Handout Project 11, listing 5 (qrnn_step), same operations."""
    n_qubits = 4

    @qml.qnode(qml.device("default.qubit", wires=n_qubits))
    def circuit():
        for i in range(n_qubits):
            qml.RY(x_t[i], wires=i)
            qml.RY(h_prev[i], wires=i)
        for i in range(n_qubits):
            qml.RX(theta[i, 0], wires=i)
            qml.RY(theta[i, 1], wires=i)
        for i in range(n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
    return np.array(circuit())


def test_handout_matches_listing():
    m, x = make("handout"), data()
    theta = m.vqc.weights[0].detach().numpy()
    h = x.new_zeros(8, 4)
    for t in range(5):
        h = m.step(x[:, t], h)
    for b in range(3):
        ref = np.zeros(4)
        for t in range(5):
            ref = listing_step(x[b, t].numpy(), ref, theta)
        assert np.allclose(h[b].detach(), ref, atol=1e-10)


def test_improved_uses_the_qlstm_circuit():
    """Same weights -> same output as a gate circuit of the final QLSTM, taken from its real config."""
    cfg = load_config(ROOT / "configs" / "qlstm_design" / "qlstm_RT_T16_n4_lr0.01.yaml")
    q, m = build_model(cfg).double().cell, make("improved")
    with torch.no_grad():
        q.vqc["c"].weights.copy_(m.vqc.weights)
    x, h = data()[:, 0], data()[:, 1] / 4
    assert torch.allclose(m.step(x, h), q._gate("c", torch.cat([x, h], -1)), atol=1e-12)


def test_sizes_and_live_weights():
    for name, n, params in (("handout", 4, 38), ("handout", 8, 70), ("improved", 4, 46), ("improved", 8, 86)):
        m = make(name, n)
        assert count_params(m) == params
        m(data(n)).square().sum().backward()
        assert (m.vqc.weights.grad.abs() > 1e-12).all()             # no dead weights


def test_statevector_equals_pennylane():
    for name, n, steps in (("handout", 4, 5), ("improved", 4, 5), ("handout", 8, 2), ("improved", 8, 2)):
        res = []
        for sim in ("pennylane", "statevector"):
            m, x = make(name, n, simulator=sim), data(n, steps).requires_grad_()
            out = m(x)
            out.square().sum().backward()
            res.append([out.detach(), x.grad] + [p.grad for p in m.parameters()])
        for a, b in zip(*res):
            assert torch.allclose(a, b, atol=1e-10), (name, n)


def test_initial_weights():
    w = torch.cat([make("handout", 8, s).vqc.weights.flatten() for s in range(20)])
    assert w.min() >= 0 and w.max() <= 2 * torch.pi and abs(w.mean() - torch.pi) < 0.4      # as in the listing


def test_invalid_options_are_rejected():
    for bad in ({"rot_order": "x"}, {"init": "x"}, {"angle_map": "x"}, {"simulator": "formula"}, {"hidden_size": 6}):
        try:
            make("improved", **bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_new_version_matches_pennylane():
    """The circuit of the new QLSTM: sizes, and the same outputs and gradients as PennyLane."""
    for n, n_params in ((4, 54), (8, 102)):
        res = []
        for sim in ("pennylane", "statevector"):
            cfg = load_config(ROOT / "configs" / "qrnn" / f"qrnn_new_T16_n{n}_lr0.01.yaml")
            cfg["model"]["simulator"] = sim
            torch.manual_seed(0)
            m = build_model(cfg).double()
            assert count_params(m) == n_params, count_params(m)
            torch.manual_seed(1)
            out = m(torch.randn(4, 3, n, dtype=torch.float64))
            out.square().sum().backward()
            res.append([out.detach()] + [p.grad for p in m.parameters()])
        for a, b in zip(*res):
            assert torch.allclose(a, b, atol=1e-10)
            assert (b.abs() > 1e-12).all()


def test_new_ablation_configs():
    """Every config differs from the new version by one option, and gives the outputs and gradients of PennyLane."""
    full = load_config(ROOT / "configs" / "qrnn" / "qrnn_new_T16_n4_lr0.01.yaml")
    files = sorted((ROOT / "configs" / "qrnn_new_ablation").glob("*.yaml"))
    assert len(files) == 8
    for f in files:
        cfg = load_config(f)
        assert cfg["data"] == full["data"] and cfg["train"] == full["train"]
        assert len([k for k in full["model"] if cfg["model"][k] != full["model"][k]]) == 1, f.stem
        res = []
        for sim in ("pennylane", "statevector"):
            cfg["model"]["simulator"] = sim
            torch.manual_seed(0)
            m = build_model(cfg).double()
            torch.manual_seed(1)
            out = m(torch.randn(4, 3, 4, dtype=torch.float64))
            out.square().sum().backward()
            res.append([out.detach()] + [p.grad for p in m.parameters()])
        for a, b in zip(*res):
            assert torch.allclose(a, b, atol=1e-10), f.stem


def test_classical_twin():
    """The plain RNN: sizes, the formula of the docstring, live weights, and the same data and training settings as the QRNN."""
    for f, h, n_params in ((4, 3, 51), (8, 5, 111)):
        cfg = load_config(ROOT / "configs" / "rnn_twins" / f"rnn_T16_f{f}_h{h}_lr0.01.yaml")
        ref = load_config(ROOT / "configs" / "qrnn" / f"qrnn_new_T16_n{f}_lr0.01.yaml")
        assert cfg["data"] == ref["data"] and cfg["train"] == ref["train"]
        torch.manual_seed(0)
        m, x = build_model(cfg).double(), data(f)
        assert count_params(m) == n_params
        r, s = m.rnn, x.new_zeros(8, h)
        for t in range(x.shape[1]):
            s = torch.tanh(x[:, t] @ r.weight_ih_l0.T + r.bias_ih_l0 + s @ r.weight_hh_l0.T + r.bias_hh_l0)
        out = m(x)
        assert torch.allclose(out, m.head(s), atol=1e-12)
        out.square().sum().backward()
        assert all((p.grad.abs() > 1e-12).all() for p in m.parameters())


def test_trainable_memory_range():
    """k and b: 2 more weights, same random start, the formula of the docstring, PennyLane gradients, all weights live."""
    for steps in (16, 64):
        cfg = load_config(ROOT / "configs" / "qrnn_kb" / f"qrnn_kb_T{steps}_n4_lr0.01.yaml")
        ref = load_config(ROOT / "configs" / "qrnn" / f"qrnn_new_T{steps}_n4_lr0.01.yaml")
        assert cfg["data"] == ref["data"] and cfg["train"] == ref["train"]
        assert cfg["model"] == {**ref["model"], "memory_range": "learned"}
    torch.manual_seed(0)
    plain = build_model(ref).double()
    res = []
    for sim in ("pennylane", "statevector"):
        cfg["model"]["simulator"] = sim
        torch.manual_seed(0)
        m = build_model(cfg).double()
        assert count_params(m) == count_params(plain) + 2 == 56
        if sim == "statevector":
            assert torch.equal(m.vqc.weights, plain.vqc.weights) and torch.equal(m.head.weight, plain.head.weight)
        with torch.no_grad():
            m.scale.fill_(1.7)
            m.bias.fill_(-0.3)
        x = data(steps=3)
        h = x[:, 1] / 4
        if sim == "statevector":
            assert torch.allclose(m.step(x[:, 0], h), torch.tanh(1.7 * plain.step(x[:, 0], h) - 0.3), atol=1e-12)
        out = m(x)
        out.square().sum().backward()
        res.append([out.detach()] + [p.grad for p in m.parameters()])
    for a, b in zip(*res):
        assert torch.allclose(a, b, atol=1e-10)
        assert (b.abs() > 1e-12).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
