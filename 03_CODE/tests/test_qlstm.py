"""Tests of the handout and improved QLSTM (pytest-compatible, or run: python tests/test_qlstm.py)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pennylane as qml  # noqa: E402
import torch  # noqa: E402

from src.models.factory import build_model, count_params  # noqa: E402
from src.quantum.circuits import circuit_stats  # noqa: E402
from src.utils import load_config  # noqa: E402

GATES = "ifoc"


def handout_step(x_t, h_prev, c_prev, params):
    """Handout listing 6 (NumPy), same operations: the reference for our handout version."""
    n_qubits = 4
    dev = qml.device("default.qubit", wires=n_qubits)

    def vqc_gate(x_t, h_prev, theta):
        @qml.qnode(dev)
        def circuit():
            for i in range(n_qubits):
                qml.RY(x_t[i], wires=i)
                qml.RY(h_prev[i], wires=i)
            for i in range(n_qubits):
                qml.RY(theta[i, 0], wires=i)
                qml.RZ(theta[i, 1], wires=i)
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            return qml.expval(qml.PauliZ(0))
        return circuit()

    def sigmoid(z):
        return 1 / (1 + np.exp(-z))

    i_t = sigmoid(vqc_gate(x_t, h_prev, params["i"]))
    f_t = sigmoid(vqc_gate(x_t, h_prev, params["f"]))
    o_t = sigmoid(vqc_gate(x_t, h_prev, params["o"]))
    c_tilde = np.tanh(vqc_gate(x_t, h_prev, params["c"]))
    c_t = f_t * c_prev + i_t * c_tilde
    return o_t * np.tanh(c_t), c_t


def make(name, **overrides):
    """Model built from the real config file, in double precision."""
    cfg = load_config(ROOT / "configs" / "qlstm" / f"{name}.yaml")
    cfg["model"].update(overrides)
    torch.manual_seed(0)
    return build_model(cfg).double()


def data(n_features=4):
    torch.manual_seed(1)
    return torch.randn(8, 5, n_features, dtype=torch.float64)


def run_cell(cell, x):
    h = c = x.new_zeros(x.shape[0], cell.hidden_size)
    for t in range(x.shape[1]):
        h, c = cell(x[:, t], (h, c))
    return h, c


def live_weights(m):
    """Per gate, how many circuit weights get a non-zero gradient."""
    m.zero_grad()
    m(data()).square().sum().backward()
    return [int((m.cell.vqc[g].weights.grad.abs() > 1e-10).sum()) for g in GATES]


def sees_only_the_sum(m):
    """True if moving an amount from x to h leaves the circuit output unchanged."""
    x, h = data()[:, 0], data()[:, 1] / 4
    a = m.cell.vqc["i"](torch.cat([x, h], -1))
    b = m.cell.vqc["i"](torch.cat([x + 0.3, h - 0.3], -1))
    return bool(torch.allclose(a, b, atol=1e-10))


def test_handout_matches_listing():
    m, x = make("handout", init_std=1.0), data()
    h, c = run_cell(m.cell, x)
    params = {g: m.cell.vqc[g].weights[0].detach().numpy() for g in GATES}
    for b in range(3):
        hr = cr = np.zeros(4)
        for t in range(x.shape[1]):
            hr, cr = handout_step(x[b, t].numpy(), hr, cr, params)
        assert np.allclose(h[b].detach(), hr, atol=1e-10) and np.allclose(c[b].detach(), cr, atol=1e-10)


def test_handout_weaknesses():
    m, x = make("handout"), data()
    assert count_params(m) == 62
    h, _ = run_cell(m.cell, x)
    assert torch.allclose(h, h[:, :1].expand_as(h), atol=1e-12)     # 4 identical memory slots
    assert live_weights(m) == [1, 1, 1, 1]                          # 7 of 8 weights dead
    x2 = x.clone()
    x2[..., 1:] += 1.0
    assert torch.allclose(m(x), m(x2), atol=1e-12)                  # features 1..3 ignored
    assert sees_only_the_sum(m)


def test_improved_fixes_them():
    m, x = make("improved"), data()
    assert count_params(m) == 68
    h, _ = run_cell(m.cell, x)
    assert (h.std(dim=1) > 1e-3).all()
    assert live_weights(m) == [8, 8, 8, 8]
    for k in range(4):
        x2 = x.clone()
        x2[..., k] += 1.0
        assert not torch.allclose(m(x), m(x2), atol=1e-6)           # every feature matters
    assert not sees_only_the_sum(m)
    for p in list(m.cell.scale.values()) + list(m.cell.bias.values()):
        assert p.grad is not None and p.grad.abs() > 0              # k and b are trainable


def test_gate_range():
    def forget_range(m):
        """Forget gate when the circuit outputs its extremes -1 and +1."""
        m.cell._gate = lambda g, z, raw=None: z
        return [m.cell._open("f", torch.tensor(v, dtype=torch.float64)).item() for v in (-1.0, 1.0)]
    assert np.allclose(forget_range(make("handout")), [0.2689, 0.7311], atol=1e-4)
    assert np.allclose(forget_range(make("improved")), [0.1192, 0.9820], atol=1e-4)


def test_each_fix_can_be_removed():
    """Improved version minus one change: exactly the matching weakness comes back."""
    m = make("improved", readout="qubit0")
    h, _ = run_cell(m.cell, data())
    assert torch.allclose(h, h[:, :1].expand_as(h), atol=1e-12)
    assert live_weights(make("improved", rot_order="ry_rz")) == [4, 4, 4, 4]
    assert sees_only_the_sum(make("improved", memory_axis="RY"))
    assert count_params(make("improved", gate_range="fixed")) == 62
    big, small = make("improved"), make("improved", init_std=0.1)
    assert torch.allclose(big.cell.vqc["i"].weights, 10 * small.cell.vqc["i"].weights, atol=1e-5)


def test_same_circuit_size():
    old = circuit_stats(4, 1, "paper", readout="qubit0")
    new = circuit_stats(4, 1, "paper", readout="all", rot_order="rz_ry", memory_axis="RX")
    assert (old["depth"], old["num_gates"]) == (new["depth"], new["num_gates"]) == (7, 19)


def test_formula_equals_pennylane():
    """Same seed -> same weights, outputs and gradients, for every variant we use."""
    variants = [("handout", {}), ("improved", {})] + [("improved", o) for o in (
        {"readout": "qubit0"}, {"rot_order": "ry_rz"}, {"memory_axis": "RY"}, {"gate_range": "fixed"},
        {"init_std": 0.1}, {"entangler": "ring"}, {"gate_range": "linear"},
        {"entangler": "ring", "gate_range": "linear"}, {"angle_scale": "learned"}, {"angle_map": "arctan"},
        {"angle_scale": "learned", "angle_map": "arctan"}, {"encoding": "concat_linear", "memory_axis": "RY"})]
    for name, o in variants:
        res = []
        for sim in ("pennylane", "formula"):
            m, x = make(name, simulator=sim, **o), data().requires_grad_()
            out = m(x)
            out.square().sum().backward()
            res.append([out.detach(), x.grad] + [p.grad for p in m.parameters()])
        assert len(res[0]) == len(res[1])
        for a, b in zip(*res):
            assert torch.allclose(a, b, atol=1e-10), (name, o)


def test_formula_equals_pennylane_6_and_8_qubits():
    from src.quantum.qlstm_cell import QLSTMClassifier
    for n, ent in ((6, "chain"), (8, "chain"), (6, "ring"), (8, "ring")):
        out = []
        for sim in ("pennylane", "formula"):
            torch.manual_seed(0)
            m = QLSTMClassifier(n, n, n_qubits=n, encoding="paper", rot_order="rz_ry", memory_axis="RX",
                                gate_range="learned", init_std=1.0, entangler=ent, simulator=sim).double()
            out.append(m(data(n)))
        assert torch.allclose(*out, atol=1e-10)


def features_reaching_slots(m, steps):
    """Matrix (slot, feature): does h after `steps` time steps depend on that feature of the first step?"""
    x = data()[:, :steps].clone().requires_grad_()
    h, _ = run_cell(m.cell, x)
    return torch.stack([torch.autograd.grad(h[:, k].sum(), x, retain_graph=True)[0][:, 0].abs().amax(0) > 1e-12
                        for k in range(4)])


def test_ring_spreads_every_feature():
    chain, ring = make("improved"), make("improved", entangler="ring")
    assert count_params(ring) == 68 and live_weights(ring) == [8, 8, 8, 8]
    assert features_reaching_slots(chain, 5).equal(torch.ones(4, 4).tril().bool())   # slot k: features 0..k, forever
    assert not features_reaching_slots(ring, 2).all()
    assert features_reaching_slots(ring, 3).all()                                    # all features after 3 steps
    assert features_reaching_slots(make("improved", gate_range="linear"), 1).sum() == 10  # W starts diagonal


def test_linear_layer():
    for ent in ("chain", "ring"):
        a, m = make("improved", entangler=ent), make("improved", entangler=ent, gate_range="linear")
        assert count_params(m) == 142
        assert torch.allclose(a(data()), m(data()), atol=1e-6)      # same model before training
        assert live_weights(m) == [8, 8, 8, 8]
        for g in GATES:
            assert (m.cell.mix[g].weight.grad.abs() > 1e-10).all()  # off-diagonal weights can learn
        with torch.no_grad():
            for g in GATES:
                m.cell.mix[g].weight.add_(0.1)
        assert features_reaching_slots(m, 1).all()                  # full W: every slot sees everything at once


def test_angle_options():
    a, s = make("improved"), make("improved", angle_scale="learned")
    t, st = make("improved", angle_map="arctan"), make("improved", angle_map="arctan", angle_scale="learned")
    assert [count_params(m) for m in (a, s, t, st)] == [68, 100, 68, 100]
    assert torch.allclose(a(data()), s(data()), atol=1e-12)         # scaling starts at 1: same model before training
    assert torch.allclose(t(data()), st(data()), atol=1e-12)
    assert not torch.allclose(a(data()), t(data()), atol=1e-3)
    for m in (s, st):
        assert live_weights(m) == [8, 8, 8, 8]
        assert all((m.cell.angle_weight[g].grad.abs() > 1e-10).all() for g in GATES)
    z = torch.rand(3, 8, dtype=torch.float64)                       # without arctan an input shifted by 2 pi looks identical
    z2 = z + 2 * torch.pi
    assert torch.allclose(a.cell._gate("i", z), a.cell._gate("i", z2), atol=1e-10)
    assert not torch.allclose(t.cell._gate("i", z), t.cell._gate("i", z2), atol=1e-3)


def test_ring_circuit_size():
    o = dict(readout="all", rot_order="rz_ry", memory_axis="RX", entangler="ring")
    s = circuit_stats(4, 1, "paper", **o)
    assert s["num_gates"] == 20 and s["gate_types"]["CNOT"] == 4


def test_statevector_equals_pennylane():
    """Outputs and all gradients, for re-uploading and for options we may combine with it."""
    two = {"n_layers": 2, "reupload": True}
    variants = [("handout", {}), ("improved", {}), ("improved", {"n_layers": 2}), ("improved", {**two}),
                ("improved", {**two, "angle_map": "arctan"}), ("improved", {**two, "angle_scale": "learned"}),
                ("improved", {**two, "entangler": "ring"}), ("improved", {**two, "rot_order": "ry_rz"}),
                ("improved", {**two, "memory_axis": "RY", "gate_range": "linear"}),
                ("improved", {**two, "n_layers": 3, "readout": "qubit0"})]
    for name, o in variants:
        res = []
        for sim in ("pennylane", "statevector"):
            m, x = make(name, simulator=sim, **o), data()[:, :3].clone().requires_grad_()
            out = m(x)
            out.square().sum().backward()
            res.append([out.detach(), x.grad] + [p.grad for p in m.parameters()])
        assert len(res[0]) == len(res[1])
        for a, b in zip(*res):
            assert torch.allclose(a, b, atol=1e-10), (name, o)


def test_statevector_equals_pennylane_6_and_8_qubits():
    from src.quantum.qlstm_cell import QLSTMClassifier
    for n in (6, 8):
        out = []
        for sim in ("pennylane", "statevector"):
            torch.manual_seed(0)
            m = QLSTMClassifier(n, n, n_qubits=n, n_layers=2, encoding="paper", rot_order="rz_ry", memory_axis="RX",
                                gate_range="learned", init_std=1.0, reupload=True, simulator=sim).double()
            out.append(m(data(n)[:, :2]))
        assert torch.allclose(*out, atol=1e-10)


def test_reuploading():
    m = make("improved", n_layers=2, reupload=True, simulator="statevector")
    assert count_params(m) == 100 and live_weights(m) == [16, 16, 16, 16]
    assert features_reaching_slots(m, 1)[0].tolist() == [True, True, False, False]   # slot 0 now also sees feature 1
    assert features_reaching_slots(m, 3).all()                                       # and everything after 3 steps


def test_formula_refuses_two_layers():
    try:
        make("improved", simulator="formula", n_layers=2)
    except ValueError:
        return
    raise AssertionError("formula accepted 2 layers")


def test_invalid_options_are_rejected():
    for bad in ({"readout": "x"}, {"rot_order": "x"}, {"memory_axis": "x"}, {"gate_range": "x"}, {"simulator": "x"}, {"entangler": "x"},
                {"angle_map": "x"}, {"angle_scale": "x"},
                {"gate_range": "linear", "readout": "qubit0"},
                {"encoding": "concat_linear"}):
        try:
            make("improved", **bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
