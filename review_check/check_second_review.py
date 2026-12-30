"""Second review, A2 and Table 8 (reads only the saved scores of the final test)."""
import csv
from pathlib import Path
import numpy as np
from scipy import stats
R = Path(__file__).resolve().parent.parent / "03_CODE/results/final_test"
P = {(r["model"], r["n"], r["steps"]): r for r in csv.DictReader(open(R / "people.csv"))}
S = {(r["model"], r["n"], r["steps"]): float(r["accuracy"]) for r in csv.DictReader(open(R / "summary.csv"))}
ids = [k for k in P["qlstm", "4", "16"] if k.isdigit()]
for T in ("16", "32", "64"):
    d = np.mean([[float(P["qlstm", n, T][k]) - float(P["lstm", n, T][k]) for k in ids] for n in "468"], 0)
    c = stats.ttest_1samp(d, 0).confidence_interval()
    print(f"T={T}: {d.mean():+.2f} ({c.low:.2f} to {c.high:.2f}), lower for {(d < 0).sum()} of 9", dict(zip(ids, d.round(2))))
f = np.load(R / "probabilities.npz"); w = np.array([(f["people"] == int(k)).sum() for k in ids])
v = np.array([float(P["qlstm", "6", "16"][k]) for k in ids])
print("accuracy", S["qlstm", "6", "16"], "| mean weighted by windows", (v * w).sum() / w.sum(), "| each person equal", v.mean())
