"""Tests of the circuit ideas and of the original (Chen) circuit (pytest-compatible, or run: python tests/test_ideas.py)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.data import har  # noqa: E402
from src.models.factory import build_model, count_params  # noqa: E402
from src.quantum import chen  # noqa: E402
from src.quantum.circuits import circuit_stats  # noqa: E402
from src.utils import load_config  # noqa: E402

PARAMS = {"reference": 100, "two_features": 100, "read_zx": 124, "slot_scale": 122, "final_rotation": 132,
          "slot_scale_final_rotation": 154, "read_zx_slot_scale": 174, "square": 100}


def config(name):
    return load_config(ROOT / "configs" / "qlstm_ideas" / f"{name}.yaml")


def path(name, n=4):
    return "two_features_T16_n4_lr0.01" if name == "two_features" else f"idea_n{n}_{name}_split0"


def make(name, n=4, **overrides):
    cfg = config(path(name, n))
    cfg["model"].update(overrides)
    torch.manual_seed(0)
    return build_model(cfg).double()


def data(name, steps=4, n=4):
    torch.manual_seed(1)
    return torch.randn(6, steps, 8 if name == "two_features" else n, dtype=torch.float64)


def test_sizes_and_live_weights():
    for name, n in PARAMS.items():
        m = make(name)
        assert count_params(m) == n, name
        m(data(name)).square().sum().backward()
        for key, p in m.named_parameters():
            assert (p.grad.abs() > 1e-12).all(), (name, key)            # nothing is dead


def test_every_input_matters():
    for name in PARAMS:
        m, x = make(name), data(name)
        for k in range(x.shape[-1]):
            x2 = x.clone()
            x2[..., k] += 0.7
            assert not torch.allclose(m(x), m(x2), atol=1e-6), (name, k)


def test_same_as_pennylane():
    for name in PARAMS:
        res = []
        for sim in ("pennylane", "statevector"):
            m, x = make(name, simulator=sim), data(name, 3).requires_grad_()
            out = m(x)
            out.square().sum().backward()
            res.append([out.detach(), x.grad] + [p.grad for p in m.parameters()])
        assert len(res[0]) == len(res[1])
        for a, b in zip(*res):
            assert torch.allclose(a, b, atol=1e-10), name


def test_six_qubits():
    """The 6-qubit versions: sizes, and the same outputs as PennyLane."""
    sizes = {"reference": 144, "read_zx": 180, "slot_scale": 180, "final_rotation": 192, "slot_scale_final_rotation": 228,
             "read_zx_slot_scale": 258, "square": 144}
    for name, n_params in sizes.items():
        a, b = (make(name, 6, simulator=s) for s in ("pennylane", "statevector"))
        x = data(name, 3, 6)
        assert count_params(b) == n_params, (name, count_params(b))
        assert torch.allclose(a(x), b(x), atol=1e-10), name


def test_starting_points():
    """slot_scale starts as exactly the reference model; final_rotation with zero angles is the reference model."""
    ref, slot, x = make("reference"), make("slot_scale"), data("reference")
    assert torch.allclose(ref(x), slot(x), atol=1e-12)
    m = make("final_rotation")
    with torch.no_grad():
        m.head.load_state_dict(ref.head.state_dict())
        for g in "ifoc":
            m.cell.vqc[g].weights.copy_(torch.cat([ref.cell.vqc[g].weights, torch.zeros(1, 4, 2)]))
    assert torch.allclose(ref(x), m(x), atol=1e-12)


def test_zero_start():
    """final_init zero: same function as the model without final rotation, and the final angles do learn."""
    cfg = config_new()
    m = build_model(cfg).double()
    cfg["model"].update(final_rotation=False, final_init="normal")
    ref = build_model(cfg).double()
    with torch.no_grad():
        ref.head.load_state_dict(m.head.state_dict())
        for g in "ifoc":
            assert (m.cell.vqc[g].weights[2] == 0).all() and (m.cell.vqc[g].weights[:2] != 0).all()
            ref.cell.vqc[g].weights.copy_(m.cell.vqc[g].weights[:2])
    torch.manual_seed(1)
    x = torch.randn(6, 4, 8, dtype=torch.float64)
    assert count_params(m) == 252
    assert torch.allclose(m(x), ref(x), atol=1e-12)
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    for _ in range(3):
        opt.zero_grad()
        m(x).square().sum().backward()
        opt.step()
    assert all((m.cell.vqc[g].weights[2] != 0).all() for g in "ifoc")


def config_new():
    return load_config(ROOT / "configs" / "qlstm_new" / "qlstm_new_zero_T32_n8_lr0.01.yaml")


def test_circuit_stats():
    for name in PARAMS:
        m = config(path(name))["model"]
        opts = {k: m[k] for k in ("readout", "rot_order", "memory_axis", "entangler", "reupload", "extra_angle", "final_rotation") if k in m}
        s = circuit_stats(4, 2, "paper", **opts)
        assert s["num_gates"] == 38 + 8 * ("extra_angle" in m) + 8 * ("final_rotation" in m), (name, s)


def test_chen_circuit():
    torch.manual_seed(0)
    m = build_model(config("chen_T16_f4_h4_lr0.01")).double()
    assert count_params(m) == 4 * 48 + 2 * 24 + 30
    v = torch.randn(5, 4, 8, dtype=torch.float64)
    z = chen.simulate(v, m.gates, m.gate_order, m.gate_signs)
    u = torch.randn(5, 2, 4, dtype=torch.float64)
    y = chen.simulate(u, m.outputs, m.out_order, m.out_signs)
    for g in range(4):
        assert torch.allclose(z[:, g], torch.stack(chen.pennylane_circuit(8, 2)(v[:, g], m.gates[g]), -1), atol=1e-10)
    for g in range(2):
        assert torch.allclose(y[:, g], torch.stack(chen.pennylane_circuit(4, 2)(u[:, g], m.outputs[g]), -1), atol=1e-10)
    assert m(data("reference")).shape == (6, 6)


def test_inner_split():
    """No validation person is used, and the two splits select different people."""
    rng = np.random.default_rng(0)
    subj = np.repeat(np.arange(1, 22), 12)
    X, y = rng.normal(size=(len(subj), 128, 9)), np.tile(np.arange(6), len(subj) // 6)
    real, har._load_split = har._load_split, lambda root, split: (X, y, subj)
    try:
        full = har.load_har_splits("x")
        inner = [har.load_har_splits("x", inner_split=k) for k in (0, 1)]
    finally:
        har._load_split = real
    val, picked = set(full.s_val), [set(s.s_val) for s in inner]
    assert not picked[0] & picked[1]
    for s, p in zip(inner, picked):
        assert len(p) == 5 and len(set(s.s_train)) == 11
        assert not (p | set(s.s_train)) & val and p | set(s.s_train) == set(full.s_train) and not p & set(s.s_train)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
