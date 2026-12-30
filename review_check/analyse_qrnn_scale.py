"""B1: QRNN with h = tanh(k<Z> + b) against the QRNN of the report. Validation accuracy (5 paired seeds) and influence of the time steps. No training.
Run from 03_CODE:  python ../review_check/analyse_qrnn_scale.py"""
import json, sys
from pathlib import Path
import numpy as np, torch
from scipy import stats
R = Path(__file__).resolve().parent.parent / "03_CODE"
sys.path[:0] = [str(R), str(R / "scripts")]
from loss_gradients import build_model, config, gradients, load_har_splits
torch.set_num_threads(2)
P = ("1", "3", "15", "25", "27")
for n, rnn in ((4, "rnn_T16_f4_h3"), (6, None), (8, "rnn_T16_f8_h5")):
    c = config("QRNN", n, 16); d = c["data"]
    s = load_har_splits(R / d["root"], 16, n, d["val_size"], d["split_seed"], d["use_pca"])
    X, Y = torch.as_tensor(s.X_train), torch.as_tensor(s.y_train)
    rows = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))[:512]
    acc, people, seeds = {}, {}, (42, 7, 123, 2024, 99)
    for name, pat in (("plain", "runs_qrnn/qrnn_new"), ("scale", "runs_qrnn_scale/qrnn_scale")):
        if name == "scale":
            c["model"].update(memory_range="learned", memory_scale=3.0)
        model, curves, kb = build_model(c), [], []
        M = []
        for sd in seeds:
            f = R / f"results/{pat}_T16_n{n}_lr0.01_s{sd}"
            M.append(json.loads((f / "metrics.json").read_text()))
            w = torch.load(f / "model.pt", weights_only=True); model.load_state_dict(w)
            kb.append([round(float(v), 2) for k, v in w.items() if v.numel() == 1])
            t = gradients(model, X[rows], Y[rows])[1]; curves.append(t / t[-1])
        acc[name] = np.array([100 * m["val"]["accuracy"] for m in M])
        people[name] = np.array([np.mean([100 * m["val"]["per_subject_accuracy"][p] for m in M]) for p in P])
        med = np.median(curves, 0)
        print(f"n={n} {name}: {acc[name].mean():.1f} ± {acc[name].std(ddof=1):.1f} {acc[name].round(1)} params {M[0].get('n_params')} best epochs {[m['best_epoch'] for m in M]}")
        print(f"    steps above 0.1: {(med > .1).sum()} each {[int((o > .1).sum()) for o in curves]}; first step {med[0]:.2g}; k,b {kb}")
    for what, x in (("seeds", acc["scale"] - acc["plain"]), ("people", people["scale"] - people["plain"])):
        i = stats.ttest_1samp(x, 0).confidence_interval(); print(f"    scale - plain over {what}: {x.mean():+.1f} ({i.low:+.1f} to {i.high:+.1f}) {x.round(1)}")
    q = [100 * json.loads(f.read_text())["val"]["accuracy"] for k in ("qlstm_new_random", "qlstm_once_final") for f in R.glob(f"results/runs_*/{k}_T16_n{n}_lr0.01_s*/metrics.json")]
    i = stats.ttest_ind(q, acc["scale"], equal_var=False).confidence_interval(); print(f"    QLSTM {np.mean(q):.1f} ({len(q)}) - scale, Welch: {np.mean(q) - acc['scale'].mean():+.1f} ({i.low:+.1f} to {i.high:+.1f})")
    if rnn:
        q = [100 * json.loads(f.read_text())["val"]["accuracy"] for f in R.glob(f"results/runs_rnn_twins/{rnn}_lr0.01_s*/metrics.json")]
        i = stats.ttest_ind(acc["scale"], q, equal_var=False).confidence_interval(); print(f"    scale - RNN {np.mean(q):.1f} ({len(q)}), Welch: {acc['scale'].mean() - np.mean(q):+.1f} ({i.low:+.1f} to {i.high:+.1f})")
