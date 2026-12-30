"""Read-only checks of the review claims. Never reads the test people."""
import csv, glob, json, os, sys
from pathlib import Path
import numpy as np, torch
from scipy import stats
torch.set_num_threads(1)
C = Path(__file__).resolve().parent.parent / "03_CODE"; os.chdir(C); sys.path[:0] = [str(C), str(C / "scripts")]
from src.models.factory import build_model
from src.quantum.statevector import StatevectorVQC
def runs(*pats): return {json.load(open(f))["seed"]: json.load(open(f)) for p in pats for f in glob.glob(f"results/{p}_lr0.01_s*/metrics.json")}
acc = lambda r: 100 * r["val"]["accuracy"]
Q = lambda n, T: runs(f"runs_*/qlstm_new_random_T{T}_n{n}", f"runs_*/qlstm_once_final_T{T}_n{n}")

print("== 2 per person")
print("keys", list(next(iter(Q(6,16).values()))["val"].keys()))
def person(rs):
    out = {}
    for r in rs.values():
        for k, v in next(v for q, v in r["val"].items() if "subject" in q or "person" in q).items(): out.setdefault(k, []).append(100 * (v["accuracy"] if isinstance(v, dict) else v))
    return {k: np.mean(v) for k, v in out.items()}
for n, h in ((4,3),(6,4),(6,3),(8,4)):
    a, b = person(Q(n,16)), person(runs(f"runs_lstm_twins/lstm_T16_f{n}_h{h}")); d = np.array([a[k]-b[k] for k in sorted(a)]); ci = stats.ttest_1samp(d,0).confidence_interval()
    print(f"n={n} h={h} per person {np.round(d,1)} mean {d.mean():.2f} interval {ci.low:.2f} to {ci.high:.2f} (half {ci.high-d.mean():.2f})")
a, b = person(Q(6,16)), person(runs("runs_qrnn/qrnn_new_T16_n6")); 
if b: d = np.array([a[k]-b[k] for k in a]); ci = stats.ttest_1samp(d,0).confidence_interval(); print("QLSTM-QRNN n=6 per person", np.round(d,1), ci)

print("== 3", sorted({m["model"]["type"] for m in json.load(open("configs/final/plan.json"))["models"]}))

print("== 4 circuit: max |d z_j / d input_k| over 200 random circuits (row j, column k); block is lower triangular")
for n in (4, 6, 8):
    torch.manual_seed(0); J = np.zeros((n, n))
    for _ in range(200 if n < 8 else 60):
        v = StatevectorVQC(n, 2, "paper", 1.0, readout="all", rot_order="rz_ry", memory_axis="RX", entangler="chain", reupload=False, final_rotation=True)
        x = torch.randn(1, 2 * n, requires_grad=True); z = v(x)[0]
        for j in range(n):
            g = torch.autograd.grad(z[j], x, retain_graph=True)[0][0].abs().numpy(); J[j] = np.maximum(J[j], np.maximum(g[:n], g[n:]))
    print(n, "highest k with influence for each j:", [int(np.flatnonzero(J[j] > 1e-5).max()) for j in range(n)]); print(np.round(J, 3) if n == 4 else "")
    sw = build_model({"model": {**yaml_swap[n]}, "data": {"n_features": n, "n_steps": 16}}) if False else None

print("== 6 weights without the second bias")
for t, F, H in (("lstm",4,3),("lstm",6,3),("lstm",6,4),("lstm",8,4),("rnn",4,3),("rnn",8,5)):
    m = build_model({"model": {"type": t, "hidden_size": H}, "data": {"n_features": F, "n_steps": 16}}); p = {k: v.numel() for k, v in m.named_parameters()}
    print(t, F, H, sum(p.values()), "->", sum(v for k, v in p.items() if "bias_hh" not in k))

print("== 7 noise losses"); rows = list(csv.DictReader(open("results/analysis/noise.csv"))); A = {}
for r in rows: A.setdefault((r["model"], r["qubits"], r["noise"], float(r["gate_error"]), int(float(r["shots"]))), []).append(float(r["accuracy"]))
for m in ("QLSTM", "QRNN"):
    for n in "468":
        base = np.mean(A[m, n, "none", 0.0, 0]); print(m, n, {f"{k[2]} {k[3]} {k[4]}": round(np.mean(v) - base, 2) for k, v in A.items() if k[:2] == (m, n) and (k[2] == "mix" or k[3] in (.005, .01, .02) or k[4] == 1024)})

print("== 8 IBM"); from noise_study import measure, observables
base = None
for n, s, f in ((4,"","B_ibm_kingston_20"),(6,"_n6","B_ibm_kingston_20_n6_v2"),(8,"_n8","B_ibm_kingston_20_n8")):
    D = np.load(f"results/ibm/input{s}.npz"); base = D["rows"] if base is None else base; y = D["y"]
    out = []
    for g in (f, f"B_ideal_20_fast{s}"):
        r = np.load(f"results/ibm/{g}.npz"); h = r["h"]; an = np.arctan(np.concatenate([D["x"], h[:, :-1]], -1)).reshape(-1, 2*n).astype(float)
        e = np.stack([measure(observables(w.astype(float), 0), an) for w in D["weights"]], 1); err = r["z"].reshape(e.shape) - e; out.append((abs(err).mean(), (err**2).mean()))
        if g == f:
            p, q = (h[:, -1] @ D["head_w"].T + D["head_b"]).argmax(1), D["logits"].argmax(1)
            print(n, "same 20 windows", bool((D["rows"] == base).all()), "changed", [(int(q[i]), int(p[i]), "true", int(y[i])) for i in np.flatnonzero(p != q)])
            var = ((1 - e**2) / 1024).mean()
    print("   mean abs ibm %.4f shots %.4f ratio %.2f | squared: ratio %.2f (theory, uncorrected shots %.2f)" % (out[0][0], out[1][0], out[1][0]/out[0][0], out[1][1]/out[0][1], var/out[0][1]))

print("== 12"); print("b", 0.7310585786300049**16, 0.73**16)
R = list(csv.DictReader(open("results/analysis/barren_plateaus.csv")))
print("starts", {r["start"] for r in R})
for st in sorted({r["start"] for r in R}):
    v = [(int(r["qubits"]), float(r["var_first"])) for r in R if (r["start"], r["layers"], r["readout"]) == (st, "2", "middle")]
    print("c", st, np.round(v, 4).tolist(), "factor all %.3f, without n=2 %.3f" % tuple(np.exp(np.polyfit(*zip(*w), 1)[0]) if False else np.exp(np.polyfit([a for a,_ in w], np.log([b for _,b in w]), 1)[0]) for w in (v, v[1:])))
q, s = {k: acc(r) for k, r in Q(4,16).items()}, {k: acc(r) for k, r in runs("runs_swap/swap_T16_n4").items()}; k = sorted(set(q) & set(s))
print("d common seeds", k, "swap all %.2f, swap common %.2f, qlstm %.2f, paired %.2f" % (np.mean(list(s.values())), np.mean([s[i] for i in k]), np.mean([q[i] for i in k]), np.mean([q[i]-s[i] for i in k])))
for v in ("no_rz_first", "no_rx_memory", "no_large_init"):
    a = [acc(r) for r in runs(f"runs_*/qlstm_RT_{v}_T16_n4").values()]; print("e", v, len(a), "%.1f +- %.1f" % (np.mean(a), np.std(a)))
print("10", stats.ttest_ind([*q.values()], [acc(r) for r in runs("runs_lstm_twins/lstm_T16_f4_h3").values()], equal_var=False).confidence_interval())
print("lstm learning rates", sorted({p.split("_lr")[1].split("_s")[0] for p in glob.glob("results/runs*/lstm*_lr*")}))
