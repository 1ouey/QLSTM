"""Gradient of the training loss in the complete final QLSTM and QRNN.  No training, the test people are not used.

python scripts/loss_gradients.py   -> results/analysis/loss_gradients.csv, loss_gradients_time.csv, loss_gradients_fit.csv and .png
1. Barren plateau: 200 random starts (the start used in training), each with 64 random training windows. Variance between starts of dL/dw:
   var_first = first RY weight of qubit 0 (QLSTM: mean of the four gate circuits), var_all = mean over all circuit weights.
2. Through time: size of dL/dx_t for every step t, divided by its value at the last step, for the random starts and the trained models.
   A small value = the loss hardly depends on what happened at step t. This is not a barren plateau.
"""
import csv
import glob
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.data.har import load_har_splits  # noqa: E402
from src.models.factory import build_model  # noqa: E402

QUBITS, STEPS, STARTS = (2, 4, 6, 8), (16, 32, 64), 200
MODELS = {"QLSTM": "configs/qlstm_sizes/qlstm_new_random_T64_n8_lr0.01.yaml", "QRNN": "configs/qrnn/qrnn_new_T64_n8_lr0.01.yaml"}


def config(name, n, steps):
    c = yaml.safe_load((ROOT / MODELS[name]).read_text())
    c["data"].update(n_steps=steps, n_features=n)
    c["model"].update(hidden_size=n, n_qubits=n)
    return c


def gradients(model, x, y):
    """Circuit gradients (circuits, layers + 1, n, 2) and the size of dL/dx_t for every step."""
    x = x.clone().requires_grad_()
    weights = [p for name, p in model.named_parameters() if name.endswith("weights")]
    *g, gx = torch.autograd.grad(torch.nn.functional.cross_entropy(model(x), y), [*weights, x])
    return torch.stack(g).numpy(), gx.pow(2).sum((0, 2)).sqrt().numpy()


def trained_runs(name, n, steps):
    """Folders of the trained models of this size (the 4-qubit, 16-step QLSTM was trained with the combinations)."""
    if name == "QRNN":
        return glob.glob(str(ROOT / f"results/runs_qrnn/qrnn_new_T{steps}_n{n}_lr0.01_s*"))
    names = ("qlstm_new_random", "qlstm_once_final")
    return [d for k in names for d in glob.glob(str(ROOT / f"results/runs_*/{k}_T{steps}_n{n}_lr0.01_s*"))]


def study(job):
    name, n, steps = job
    torch.set_num_threads(1)
    c = config(name, n, steps)
    d = c["data"]
    s = load_har_splits(ROOT / d["root"], steps, n, d["val_size"], d["split_seed"], d["use_pca"])
    X, Y = torch.as_tensor(s.X_train), torch.as_tensor(s.y_train)
    grads, times = [], []
    for k in range(STARTS):
        torch.manual_seed(k)
        model = build_model(c)
        rows = torch.randperm(len(X))[:64]
        g, t = gradients(model, X[rows], Y[rows])
        grads.append(g)
        times.append(t / t[-1])
    rows = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))[:512]
    after = []
    for folder in trained_runs(name, n, steps):
        model.load_state_dict(torch.load(Path(folder) / "model.pt", weights_only=True))
        t = gradients(model, X[rows], Y[rows])[1]
        after.append(t / t[-1])
    print("done", *job, "trained models:", len(after), flush=True)
    return job, np.stack(grads), np.stack(times), np.array(after)


def main():
    jobs = sorted(((m, n, t) for m in MODELS for n in QUBITS for t in STEPS), key=lambda j: -(j[0] == "QLSTM") * 3 * j[1] * j[2] - j[1] * j[2])
    with ProcessPoolExecutor(4) as pool:
        done = {r[0]: r[1:] for r in pool.map(study, jobs)}
    out, rows, curves, fits = ROOT / "results/analysis", [], [], []
    for name in MODELS:
        for steps in STEPS:
            for n in QUBITS:
                g, start, after = done[name, n, steps]
                rows.append([name, steps, n, g[:, :, 0, 0, 0].var(0).mean(), g.var(0).mean()])
                for state, v in (("random start", start), ("trained", after)):
                    curves += [[name, steps, n, state, len(v), t + 1, m] for t, m in enumerate(np.median(v, 0) if len(v) else [])]
            for what, pick in (("first", lambda a: a[:, :, 0, 0, 0]), ("all", lambda a: a.reshape(len(a), -1))):
                fits.append([name, steps, what, *fit_many({n: pick(done[name, n, steps][0]) for n in QUBITS})])
    for file, head, data in (("loss_gradients", ["model", "steps", "qubits", "var_first", "var_all"], rows),
                             ("loss_gradients_time", ["model", "steps", "qubits", "state", "models", "step", "relative_size"], curves),
                             ("loss_gradients_fit", ["model", "steps", "weights", "factor_per_qubit", "low", "high"], fits)):
        with open(out / f"{file}.csv", "w", newline="") as f:
            csv.writer(f).writerows([head, *data])
    plot(rows, curves, out / "loss_gradients.png")


def fit_many(grads):
    """barren_plateaus.fit for several weights per start: variance of each weight, then their mean."""
    rng, n = np.random.default_rng(0), np.array(list(grads))
    factor = lambda v: np.exp(np.polyfit(n, np.log(v), 1)[0])  # noqa: E731
    boot = [factor([g[rng.integers(0, len(g), len(g))].var(0).mean() for g in grads.values()]) for _ in range(1000)]
    return factor([g.var(0).mean() for g in grads.values()]), *np.percentile(boot, [2.5, 97.5])


def plot(rows, curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    colours = {"QLSTM": "#08519c", "QRNN": "#d95f0e"}
    for name in MODELS:
        for steps, style, mark in zip(STEPS, ("-", "--", ":"), "osD"):
            axes[0].semilogy(QUBITS, [r[4] for r in rows if r[0] == name and r[1] == steps], style, marker=mark, color=colours[name],
                             label=f"{name}, {steps} steps")
        for ax, state in zip(axes[1:], ("random start", "trained")):
            for n, style in zip((4, 6), ("-", "--")):
                v = [c for c in curves if c[:4] == [name, 64, n, state]]
                ax.semilogy([c[5] for c in v], [c[6] for c in v], style, color=colours[name], label=f"{name}, {n} qubits")
    axes[0].set(xlabel="number of qubits", ylabel="variance of the loss gradient", xticks=QUBITS, title="Loss gradient, random starts")
    for ax, title in zip(axes[1:], ("random start, 64 steps", "trained models, 64 steps")):
        ax.set(xlabel="time step", ylabel="influence on the loss (last step = 1)", title=title)
    for ax in axes:
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    main()
