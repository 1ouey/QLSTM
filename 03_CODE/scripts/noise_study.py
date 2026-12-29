"""Simulated noise on the trained final QLSTM and QRNN with 4, 6 and 8 qubits, T=16.  No training; all 1,801 validation windows.

python scripts/noise_study.py   -> results/analysis/noise.csv (one row per trained model and noise setting) and noise.png
Settings, one at a time: gate errors (error rate r of every CNOT, r/10 for every single-qubit gate, depolarising), reading errors (a bit is read wrong with
probability e), number of shots; then a mix close to IBM Kingston: r = 0.2%, e = 0.7%, 1,024 shots.
The noise is exact (no random trajectories). The part of a circuit after the encoding does not depend on the data, so the measured observables are
moved back through it once (Heisenberg picture, Pauli coefficients) and then combined with the encoded state of every window.
"""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from loss_gradients import config, trained_runs  # noqa: E402
from src.data.har import load_har_splits  # noqa: E402
from src.models.factory import build_model  # noqa: E402

GATE, READ, SHOTS = (0.001, 0.0025, 0.005, 0.01, 0.02, 0.05), (0.005, 0.01, 0.02, 0.05), (128, 512, 1024, 4096)
SETTINGS = [("none", 0, 0, 0), *(("gates", r, 0, 0) for r in GATE), *(("reading", 0, e, 0) for e in READ),
            *(("shots", 0, 0, s) for s in SHOTS), ("mix", 0.002, 0.007, 1024)]
PAULI = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
PAIRS = np.array([np.kron(a, b) for a in PAULI for b in PAULI])
CX = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])


def transfer(u, basis):
    """Matrix of the gate u on Pauli coefficients."""
    return np.einsum("aij,jk,bkl,li->ab", basis, u, basis, u.conj().T).real / len(u)


def rotation(ry, rz):
    c, s = np.cos(ry / 2), np.sin(ry / 2)
    return transfer(np.array([[c, -s], [s, c]]) @ np.diag([np.exp(-0.5j * rz), np.exp(0.5j * rz)]), PAULI)


def observables(w, r):
    """Pauli coefficients of Z on every qubit, moved back to just after the encoding: (n, 4, ..., 4). w: (layers + 1, n, [RY, RZ])."""
    n = w.shape[1]
    o = np.zeros((n, *[4] * n))
    for q in range(n):
        o[(q, *[3 if k == q else 0 for k in range(n)])] = 1
    one = np.array([1, *[1 - 2 * r / 10] * 3])                       # average error rate -> shrinking of the Pauli coefficients
    two = np.array([1, *[1 - 4 * r / 3] * 15])
    cnot = transfer(CX, PAIRS) * two                                  # backwards: first the noise, then the gate
    for layer in reversed(range(len(w))):
        if layer < len(w) - 1:
            for q in reversed(range(n - 1)):
                o = np.moveaxis(o, (q + 1, q + 2), (-2, -1))
                o = (o.reshape(-1, 16) * two @ (cnot / two)).reshape(o.shape)
                o = np.moveaxis(o, (-2, -1), (q + 1, q + 2))
        for q in range(n):
            o = np.moveaxis(np.moveaxis(o, q + 1, -1) * one @ rotation(*w[layer, q]), -1, q + 1)
    return o


def measure(o, angles):
    """<Z> of every qubit for the angles (B, 2n) = [RY, RX] of the encoding."""
    n = len(o)
    a, b = angles[:, :n], angles[:, n:]
    bloch = np.stack([np.ones_like(a), np.sin(a), -np.cos(a) * np.sin(b), np.cos(a) * np.cos(b)], -1)       # (B, n, 4)

    def product(qubits):
        v = np.ones((len(a), 1))
        for q in qubits:
            v = (v[:, :, None] * bloch[:, q, None]).reshape(len(a), -1)
        return v
    left, right = product(range(n // 2)), product(range(n // 2, n))
    return np.stack([((left @ m) * right).sum(1) for m in o.reshape(n, left.shape[1], right.shape[1])], 1)


def sigmoid(v):
    return 1 / (1 + np.exp(-v))


def run(model, x, setting, seed=0):
    """Class scores and all measured <Z> (windows, steps, circuits, n) of a trained model under one noise setting."""
    _, r, e, shots = setting
    rng, p = np.random.default_rng(seed), {k: v.detach().double().numpy() for k, v in model.named_parameters()}
    lstm = "vqc.weights" not in p
    circuits = [observables(p[f"cell.vqc.{g}.weights"], r) for g in "ifoc"] if lstm else [observables(p["vqc.weights"], r)]
    h = c = np.zeros((len(x), x.shape[2]))
    seen = []
    for t in range(x.shape[1]):
        angles = np.arctan(np.concatenate([x[:, t], h], 1))
        z = np.stack([measure(o, angles) for o in circuits], 1) * (1 - 2 * e)
        if shots:
            z = 2 * rng.binomial(shots, np.clip((1 + z) / 2, 0, 1)) / shots - 1
        seen.append(z)
        if lstm:
            i, f, o = (sigmoid(p[f"cell.scale.{g}"] * z[:, k] + p[f"cell.bias.{g}"]) for k, g in enumerate("ifo"))
            c = f * c + i * np.tanh(z[:, 3])
            h = o * np.tanh(c)
        else:
            h = z[:, 0]
    return h @ p["head.weight"].T + p["head.bias"], np.stack(seen, 1)


def study(job):
    name, n, folder = job
    torch.set_num_threads(1)
    c = config(name, n, 16)
    d = c["data"]
    s = load_har_splits(ROOT / d["root"], 16, n, d["val_size"], d["split_seed"], d["use_pca"])
    x, model = s.X_val.astype(float), build_model(c)
    model.load_state_dict(torch.load(Path(folder) / "model.pt", weights_only=True))
    rows, exact = [], None
    for setting in SETTINGS:
        scores, z = run(model, x, setting)
        answer = scores.argmax(1)
        if exact is None:
            exact, z0 = answer, z
            known = json.loads((Path(folder) / "metrics.json").read_text())["val"]["accuracy"]
            assert abs((answer == s.y_val).mean() - known) < 1e-9, (folder, (answer == s.y_val).mean(), known)
        rows.append([name, n, Path(folder).name.split("_s")[-1], *setting, 100 * (answer == s.y_val).mean(), 100 * (answer == exact).mean(),
                     abs(z - z0).mean(), abs(z - z0)[..., -1].mean()])
    print("done", name, n, Path(folder).name, flush=True)
    return rows


def main():
    jobs = [(m, n, f) for n in (8, 6, 4) for m in ("QLSTM", "QRNN") for f in sorted(trained_runs(m, n, 16))]
    with ProcessPoolExecutor(4) as pool:
        rows = [r for part in pool.map(study, jobs) for r in part]
    out = ROOT / "results/analysis"
    with open(out / "noise.csv", "w", newline="") as f:
        csv.writer(f).writerows([["model", "qubits", "seed", "noise", "gate_error", "reading_error", "shots", "accuracy", "same_class",
                                  "z_error", "z_error_last_qubit"], *rows])
    plot(rows, out / "noise.png")


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), sharey=True)
    for name, colour in (("QLSTM", "#08519c"), ("QRNN", "#d95f0e")):
        for n, style, mark in zip((4, 6, 8), (":", "--", "-"), "osD"):
            for ax, kind, column, scale in zip(axes, ("gates", "reading", "shots"), (4, 5, 6), (100, 100, 1)):
                sel = [r for r in rows if r[:2] == [name, n] and r[3] in ((kind, "none") if kind != "shots" else (kind,))]
                v = sorted({r[column] for r in sel})
                ax.plot([k * scale for k in v], [np.mean([r[7] for r in sel if r[column] == k]) for k in v], style, marker=mark, ms=4,
                        color=colour, label=f"{name}, {n} qubits")
    for ax, label in zip(axes, ("error rate of a CNOT (%)", "bits read wrong (%)", "number of shots")):
        ax.set_xlabel(label)
        ax.grid(alpha=0.3)
    axes[2].set_xscale("log", base=2)
    axes[0].set_ylabel("validation accuracy (%)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    main()
