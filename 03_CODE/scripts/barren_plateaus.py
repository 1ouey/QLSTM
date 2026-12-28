"""Barren plateaus of the frozen gate circuit: how much the gradient varies between random circuits.  No training.

python scripts/barren_plateaus.py            -> results/analysis/barren_plateaus.csv, barren_plateaus_fit.csv and .png
For every size: 500 circuits with random weights and random inputs, one gradient each. Gradient of <Z> on the first, middle and last qubit
with respect to the first RY weight of qubit 0 (var_first) and to every weight (var_all = mean of the variances).
Starts: uniform = angles in [0, 2 pi), as in McClean et al. 2018; ours = normal, std 1, the start of the QLSTM.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.quantum.statevector import _tables, simulate  # noqa: E402

QUBITS, LAYERS, STARTS, DRAWS, CHUNK = (2, 4, 6, 8, 10), (1, 2, 4, 8), ("uniform", "ours"), 500, 100
READOUTS = {"first": lambda n: 0, "middle": lambda n: (n - 1) // 2, "last": lambda n: n - 1}


def draw(n, layers, start, draws, gen):
    """Weights (layers + 1, draws, n, 2) and angles (1, draws, 2n) = arctan of the features and of the memory."""
    shape = (layers + 1, draws, n, 2)
    w = torch.rand(shape, generator=gen, dtype=torch.float64) * 2 * np.pi if start == "uniform" else \
        torch.randn(shape, generator=gen, dtype=torch.float64)
    x = torch.randn(1, draws, n, generator=gen, dtype=torch.float64)           # features are standardised
    h = torch.rand(1, draws, n, generator=gen, dtype=torch.float64) * 2 - 1    # the memory stays in (-1, 1)
    return w, torch.atan(torch.cat([x, h], -1))


def gradients(w, angles, qubit):
    """d<Z_qubit>/d(weights) of every circuit; the circuits are independent, so the gradient of the sum gives them all."""
    order, signs = _tables(w.shape[2], "chain")
    w = w.clone().requires_grad_()
    z = simulate(angles, w, order, signs, rot_order="rz_ry", memory_axis="RX", final_rotation=True)
    return torch.autograd.grad(z[0, :, qubit].sum(), w)[0]


def fit(grads, seed=0):
    """Factor by which the variance changes per added qubit, from a line through log(variance), with a 95% bootstrap interval."""
    rng, n = np.random.default_rng(seed), np.array(list(grads))
    factor = lambda v: np.exp(np.polyfit(n, np.log(v), 1)[0])  # noqa: E731
    boot = [factor([g[rng.integers(0, len(g), len(g))].var() for g in grads.values()]) for _ in range(1000)]
    return factor([g.var() for g in grads.values()]), *np.percentile(boot, [2.5, 97.5])


def main():
    torch.set_num_threads(4)
    gen, rows, first = torch.Generator().manual_seed(42), [], {}
    for start in STARTS:
        for layers in LAYERS:
            for n in QUBITS:
                parts = [draw(n, layers, start, CHUNK, gen) for _ in range(DRAWS // CHUNK)]
                for name, pick in READOUTS.items():
                    g = torch.cat([gradients(w, a, pick(n)) for w, a in parts], 1).numpy()
                    first.setdefault((start, layers, name), {})[n] = g[0, :, 0, 0]
                    rows.append([start, layers, n, name, g[0, :, 0, 0].mean(), g[0, :, 0, 0].var(), g.var(1).mean()])
            print("done", start, layers, "layers", flush=True)
    out = ROOT / "results/analysis"
    out.mkdir(exist_ok=True)
    with open(out / "barren_plateaus.csv", "w", newline="") as f:
        csv.writer(f).writerows([["start", "layers", "qubits", "readout", "mean_first", "var_first", "var_all"], *rows])
    fits = [[*k, *fit(v)] for k, v in first.items()]
    with open(out / "barren_plateaus_fit.csv", "w", newline="") as f:
        csv.writer(f).writerows([["start", "layers", "readout", "factor_per_qubit", "low", "high"], *fits])
    plot(rows, out / "barren_plateaus.png")


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharex=True, sharey=True)
    for i, start in enumerate(STARTS):
        for j, name in enumerate(READOUTS):
            ax = axes[i, j]
            for layers, colour, mark in zip(LAYERS, ("#9ecae1", "#4292c6", "#08519c", "#08234d"), "osD^"):
                v = [r[5] for r in rows if r[0] == start and r[1] == layers and r[3] == name]
                ax.semilogy(QUBITS, v, color=colour, marker=mark, label=f"{layers} layer" + "s" * (layers > 1))
            ax.set_title(f"{name} qubit, {'uniform start' if start == 'uniform' else 'our start (std 1)'}", fontsize=10)
            ax.grid(alpha=0.3)
            ax.set_xticks(QUBITS)
            if i == 1:
                ax.set_xlabel("number of qubits")
            if j == 0:
                ax.set_ylabel("gradient variance")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    main()
