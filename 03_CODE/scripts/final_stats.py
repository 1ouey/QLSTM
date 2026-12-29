"""Statistics of the final test, from the saved probabilities (the models are not run again).   python scripts/final_stats.py

Writes results/final_test/: summary.csv, differences.csv, recall.csv, people.csv, confusion.json.
Two intervals for every difference: over the seeds (Welch) and over the 9 test people (paired, each person averaged over the seeds).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.training.train import metrics  # noqa: E402

OUT, SEEDS = ROOT / "results/final_test", (42, 7, 123, 2024, 99)
NAMES, SIZES, STEPS = ("qlstm", "lstm", "qrnn"), (4, 6, 8), (16, 32, 64)


def save(name, head, rows):
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        csv.writer(f).writerows([head, *rows])


def holm(p):
    order, out, worst = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, min(1.0, p[i] * (len(p) - rank)))
        out[i] = worst
    return out


def main():
    f = np.load(OUT / "probabilities.npz")
    y, people = f["y"], f["people"]
    M = {(m, n, t): [metrics(y, (p := f[f"{m}_T{t}_n{n}_s{s}"]).argmax(1), p, people) for s in SEEDS] for m in NAMES for n in SIZES for t in STEPS}
    acc = {k: np.array([100 * r["accuracy"] for r in v]) for k, v in M.items()}
    person = {k: np.mean([[100 * r["per_subject_accuracy"][s] for s in sorted(r["per_subject_accuracy"])] for r in v], 0) for k, v in M.items()}
    dev = {(m["name"]): m for m in json.loads((ROOT / "configs/final/plan.json").read_text())["models"]}
    assert len(dev) == len(M)

    print(f"majority class (laying): {100 * np.mean(y == 5):.1f}")
    rows = []
    for t in STEPS:
        for m in NAMES:
            for n in SIZES:
                k, v = (m, n, t), M[m, n, t]
                rows.append([m, n, t, acc[k].mean(), acc[k].std(), 100 * np.mean([r["macro_f1"] for r in v]), np.mean([r["auc_ovr"] for r in v]), acc[k].min(), acc[k].max()])
                print("T=%d %-5s n=%d  %.1f +- %.1f  F1 %.1f  AUC %.3f  (%.1f to %.1f)" % (t, m, n, *rows[-1][3:]))
    save("summary", ["model", "n", "steps", "accuracy", "sd", "macro_f1", "auc", "lowest", "highest"], rows)

    rows = []
    pairs = [("qlstm", n, t, o, n, t) for o in ("lstm", "qrnn") for t in STEPS for n in SIZES] + [(m, n, 64, m, n, 16) for m in NAMES for n in SIZES] \
        + [("qlstm", 6, t, "qlstm", 4, t) for t in STEPS] + [("qlstm", 8, t, "qlstm", 6, t) for t in STEPS]
    for a in pairs:
        i, j = a[:3], a[3:]
        w = stats.ttest_ind(acc[i], acc[j], equal_var=False)
        q = stats.ttest_rel(person[i], person[j])
        c, d = w.confidence_interval(), q.confidence_interval()
        rows.append([*a, acc[i].mean() - acc[j].mean(), c.low, c.high, w.pvalue, (person[i] - person[j]).mean(), d.low, d.high, q.pvalue, int((person[i] > person[j]).sum())])
    for first in (0, 9):
        h, hp = holm([r[9] for r in rows[first:first + 9]]), holm([r[13] for r in rows[first:first + 9]])
        for r, x, z in zip(rows[first:first + 9], h, hp):
            r += [x, z]
    for r in rows:
        print("%s n=%d T=%d minus %s n=%d T=%d: %+.1f (%+.1f to %+.1f) seeds | %+.1f (%+.1f to %+.1f) people, better for %d of 9" % (*r[:9], *r[10:13], r[14]),
              "| Holm p %.3f / %.3f" % tuple(r[15:]) if len(r) > 15 else "")
    save("differences", ["model", "n", "steps", "other", "other_n", "other_steps", "difference", "seeds_low", "seeds_high", "seeds_p", "people_difference", "people_low", "people_high",
                         "people_p", "people_better", "seeds_holm", "people_holm"], rows)

    confusion = {k: np.sum([r["confusion"] for r in v], 0) for k, v in M.items()}
    rows = [[*k, *(100 * np.diag(c) / c.sum(1))] for k, c in confusion.items()]
    save("recall", ["model", "n", "steps", "walking", "upstairs", "downstairs", "sitting", "standing", "laying"], rows)
    print("recall, T=16: walking upstairs downstairs sitting standing laying")
    for r in rows:
        if r[2] == 16:
            print(r[0], r[1], np.round(r[3:], 0).astype(int))
    names = sorted(np.unique(people).tolist())
    save("people", ["model", "n", "steps", *names], [[*k, *v] for k, v in person.items()])
    print("people, T=16:", names)
    for k, v in person.items():
        if k[2] == 16:
            print(k[0], k[1], np.round(v, 1), "best minus worst %.1f" % np.ptp(v))
    (OUT / "confusion.json").write_text(json.dumps({f"{m}_T{t}_n{n}": c.tolist() for (m, n, t), c in confusion.items()}))


if __name__ == "__main__":
    main()
