"""Fair block against the frozen QLSTM, old block and LSTM: validation accuracy, T=16, paired on common seeds."""
import glob, json, re
from pathlib import Path
import numpy as np
from scipy import stats
R = Path(__file__).resolve().parent.parent / "03_CODE/results"
def load(*names):
    d = {}
    for name in names:
        for f in glob.glob(str(R / f"{name}_lr0.01_s*/metrics.json")):
            m = json.load(open(f)); d[int(re.search(r"_s(\d+)/", f)[1])] = (m, f)
    return d
k = None
for n, h in ((4, 3), (6, 4), (8, 4)):
    M = {"fair": load(f"runs_swap_fair/swap_fair_T16_n{n}"), "old": load(f"runs_swap/swap_T16_n{n}"),
         "QLSTM": load(f"runs_*/qlstm_new_random_T16_n{n}", f"runs_*/qlstm_once_final_T16_n{n}"), "LSTM": load(f"runs_lstm_twins/lstm_T16_f{n}_h{h}")}
    A = {a: {s: 100 * v[0]["val"]["accuracy"] for s, v in d.items()} for a, d in M.items()}
    print(f"n={n}", {a: f"{np.mean(list(d.values())):.1f} ± {np.std(list(d.values()), ddof=1):.1f} ({len(d)})" for a, d in A.items() if len(d) > 1})
    print("   fair per seed", {s: round(v, 1) for s, v in A["fair"].items()}, "best epochs", [v[0]["best_epoch"] for v in M["fair"].values()])
    c = sorted(set(A["fair"]) & set(A["QLSTM"]))
    if len(c) > 1:
        x = np.array([A["QLSTM"][s] - A["fair"][s] for s in c]); i = stats.ttest_1samp(x, 0).confidence_interval(); print(f"   QLSTM - fair, paired on {c}: {x.mean():+.1f} ({i.low:+.1f} to {i.high:+.1f})")
    P = lambda d, ss: {p: np.mean([100 * d[s][0]["val"]["per_subject_accuracy"][p] for s in ss]) for p in ("1", "3", "15", "25", "27")}
    if len(c) > 1:
        a, b = P(M["QLSTM"], c), P(M["fair"], c); x = np.array([a[p] - b[p] for p in a]); i = stats.ttest_1samp(x, 0).confidence_interval()
        print(f"   over people: {x.mean():+.1f} ({i.low:+.1f} to {i.high:+.1f})", dict(zip(a, x.round(1))))
    f, q = list(A["fair"].values()), list(A["QLSTM"].values())
    if len(f) > 1:
        i = stats.ttest_ind(q, f, equal_var=False).confidence_interval(); print(f"   Welch QLSTM - fair: {np.mean(q)-np.mean(f):+.1f} ({i.low:+.1f} to {i.high:+.1f})")
        l = list(A["LSTM"].values()); i = stats.ttest_ind(l, f, equal_var=False).confidence_interval(); print(f"   Welch LSTM - fair: {np.mean(l)-np.mean(f):+.1f} ({i.low:+.1f} to {i.high:+.1f})")
        a, b = P(M["QLSTM"], M["QLSTM"]), P(M["fair"], M["fair"]); x = np.array([a[p] - b[p] for p in a]); i = stats.ttest_1samp(x, 0).confidence_interval()
        print(f"   over people, all seeds: {x.mean():+.1f} ({i.low:+.1f} to {i.high:+.1f})", dict(zip(a, x.round(1))))
