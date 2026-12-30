"""Two measurements on models that are already trained (validation or training people, no training).   python scripts/extra_checks.py [influence|noise]

results/analysis/noise_fitted.csv: noise at the level fitted on IBM Kingston (CNOT error 1%, readout error 0.7%, 1,024 shots), T=16.
results/analysis/influence_classical.csv: influence of every time step in the trained LSTMs and RNNs, same method as loss_gradients.py.
"""
import csv
import glob
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

import loss_gradients
import noise_study
from loss_gradients import ROOT, load_har_splits, trained_runs
from src.models.factory import build_model

noise_study.SETTINGS = [("none", 0, 0, 0), ("mix fitted", 0.01, 0.007, 1024)]
TWINS = [("lstm", 4, 3), ("lstm", 6, 4), ("lstm", 8, 4), ("rnn", 4, 3), ("rnn", 8, 5)]


def influence(job):
    kind, n, hidden, steps = job
    torch.set_num_threads(1)
    d = loss_gradients.config("QLSTM", n, steps)["data"]
    s = load_har_splits(ROOT / d["root"], steps, n, d["val_size"], d["split_seed"], d["use_pca"])
    X, Y = torch.as_tensor(s.X_train), torch.as_tensor(s.y_train)
    rows = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))[:512]
    model, out = build_model({"model": {"type": kind, "hidden_size": hidden}, "data": d}), []
    for folder in sorted(glob.glob(str(ROOT / f"results/runs_{kind}_twins/{kind}_T{steps}_f{n}_h{hidden}_lr0.01_s*"))):
        model.load_state_dict(torch.load(Path(folder) / "model.pt", weights_only=True))
        x = X[rows].clone().requires_grad_()
        g, = torch.autograd.grad(torch.nn.functional.cross_entropy(model(x), Y[rows]), x)
        t = g.pow(2).sum((0, 2)).sqrt().numpy()
        out.append(t / t[-1])
    m = np.median(out, 0)
    print(f"{kind} n={n} T={steps}: {len(out)} models, first step {m[0]:.2g}, steps above 0.1: {(m > 0.1).sum()} (each: {[(int((o > 0.1).sum())) for o in out]})", flush=True)
    return [[kind, steps, n, len(out), k + 1, float(v)] for k, v in enumerate(m)]


def write(name, head, rows):
    with open(ROOT / f"results/analysis/{name}.csv", "w", newline="") as f:
        csv.writer(f).writerows([head, *rows])


def main():
    with ProcessPoolExecutor(3) as pool:
        if "noise" not in sys.argv:
            rows = [r for part in pool.map(influence, [(*k, t) for k in TWINS for t in (16, 32, 64)]) for r in part]
            write("influence_classical", ["model", "steps", "features", "models", "step", "relative_size"], rows)
        if "influence" in sys.argv:
            return
        jobs = [(m, n, f) for n in (8, 6, 4) for m in ("QLSTM", "QRNN") for f in sorted(trained_runs(m, n, 16))]
        rows = [r for part in pool.map(noise_study.study, jobs) for r in part]
    write("noise_fitted", ["model", "qubits", "seed", "noise", "gate_error", "reading_error", "shots", "accuracy", "same_class", "z_error", "z_error_last_qubit"], rows)
    for m in ("QLSTM", "QRNN"):
        for n in (4, 6, 8):
            a, b = (np.mean([r[7] for r in rows if r[0] == m and r[1] == n and r[3] == k]) for k in ("none", "mix fitted"))
            print(f"{m} {n} qubits: {a:.1f} -> {b:.1f} ({b - a:+.1f})")


if __name__ == "__main__":
    main()
