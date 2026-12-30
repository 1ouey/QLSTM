"""Cross-validation over all 30 people (Part C), decided AFTER the final test.

python scripts/cross_validation.py plan          writes configs/crossval/plan.json (folds, models, epochs); refuses to overwrite it
python scripts/cross_validation.py one NAME FOLD SEED      one run -> results/crossval/NAME_fF_sS/
python scripts/cross_validation.py stats         results/crossval/people.csv and differences.csv

ANALYSIS PLAN, fixed and committed before the training
- 6 features, 16 steps, 3 seeds, 5 folds of 6 people drawn at random once. Trained on 24 people, tested on the 6 others.
- z-score, PCA and second z-score fitted on the 24 people only. Nothing is tuned, no early stopping, no choice after the results.
- Epochs already fixed: QLSTM 57, LSTM 19, QRNN 118 (configs/final/plan.json); fair classical block 100 (median best epoch of its 5 development runs).
- Per person: accuracy averaged over the 3 seeds. Models are compared with the 30 paired differences: mean and 95% t interval (29 degrees of freedom).
- PRIMARY comparison: QLSTM minus LSTM. Secondary, without correction: QLSTM minus QRNN, QLSTM minus fair block.
- Also given, descriptive only: the same differences for the 16 training, 5 validation and 9 test people of the main study.
- Limits: the design was developed on 21 of these people, and the folds share training people, so the intervals are approximate.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
PLAN, OUT = ROOT / "configs/crossval/plan.json", ROOT / "results/crossval"
VALIDATION, TEST = (1, 3, 15, 25, 27), (2, 4, 9, 10, 12, 13, 18, 20, 24)


def write_plan():
    if PLAN.exists():
        raise SystemExit("the plan already exists")
    import yaml
    final = {m["name"]: m for m in json.loads((ROOT / "configs/final/plan.json").read_text())["models"]}
    models = [{k: final[f"{name}_T16_n6"][k] for k in ("name", "model", "n_steps", "n_features", "epochs", "train")} for name in ("qlstm", "lstm", "qrnn")]
    assert [m["epochs"] for m in models] == [57, 19, 118]
    best = [json.loads(f.read_text())["best_epoch"] for f in (ROOT / "results/runs_swap_fair").glob("swap_fair_T16_n6_*/metrics.json")]
    assert len(best) == 5
    block = yaml.safe_load((ROOT / "configs/swap_fair/swap_fair_T16_n6_lr0.01.yaml").read_text())
    models.append(dict(models[0], name="fair_block_T16_n6", model=block["model"], epochs=int(np.median(best))))
    people = np.random.default_rng(42).permutation(np.arange(1, 31))
    PLAN.parent.mkdir(parents=True, exist_ok=True)
    PLAN.write_text(json.dumps({"seeds": [42, 7, 123], "folds": [sorted(map(int, p)) for p in people.reshape(5, 6)], "models": models}, indent=1))
    print("wrote", PLAN)


def load_all():
    from src.data.har import _load_split
    X, y, people = map(np.concatenate, zip(*(_load_split(ROOT.parent / "UCI HAR Dataset", s) for s in ("train", "test"))))
    assert len(y) == 10299 and len(np.unique(people)) == 30
    return X, y, people


def train(name, fold, seed, out=None, epochs=None):
    import torch

    from src.data.har import HARPreprocessor, make_loader
    from src.models.factory import build_model, count_params
    from src.utils import set_seed, setup_runtime
    plan = json.loads(PLAN.read_text())
    m = next(m for m in plan["models"] if m["name"] == name)
    out, epochs = out or OUT / f"{name}_f{fold}_s{seed}", epochs or m["epochs"]
    runtime = setup_runtime(1, True, "cpu")
    set_seed(seed)
    X, y, people = load_all()
    test = np.isin(people, plan["folds"][fold])
    assert len(np.unique(people[~test])) == 24 and len(np.unique(people[test])) == 6
    pre = HARPreprocessor(m["n_steps"], m["n_features"], True).fit(X[~test])
    loader = make_loader(pre.transform(X[~test]), y[~test], m["train"]["batch_size"], shuffle=True, seed=seed)
    model = build_model({"model": m["model"], "data": {"n_features": m["n_features"], "n_steps": m["n_steps"]}})
    opt = torch.optim.Adam(model.parameters(), lr=m["train"]["lr"], weight_decay=m["train"]["weight_decay"])
    history, start = [], time.perf_counter()
    for epoch in range(1, epochs + 1):
        total = 0
        for a, b in loader:
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(a), b)
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        history.append((epoch, total / (~test).sum()))
    seconds = time.perf_counter() - start
    with torch.no_grad():
        p = torch.cat([torch.softmax(model(b), 1) for b in torch.as_tensor(pre.transform(X[test])).split(256)]).numpy()
    right = p.argmax(1) == y[test]
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    np.savez_compressed(out / "probabilities.npz", p=p, y=y[test], people=people[test])
    with open(out / "history.csv", "w", newline="") as f:
        csv.writer(f).writerows([("epoch", "train_loss"), *history])
    (out / "metrics.json").write_text(json.dumps({
        "name": name, "fold": fold, "seed": seed, "epochs": epochs, "n_params": count_params(model), "train_seconds": seconds,
        "train_loss": history[-1][1], "accuracy": float(right.mean()), "runtime": runtime,
        "per_subject_accuracy": {int(k): float(right[people[test] == k].mean()) for k in plan["folds"][fold]}}, indent=1))


def stats():
    from scipy.stats import ttest_1samp
    plan, ids, table = json.loads(PLAN.read_text()), list(range(1, 31)), {}
    for m in plan["models"]:
        runs = [json.loads(f.read_text()) for f in OUT.glob(f"{m['name']}_f*_s*/metrics.json")]
        if len(runs) != 15:
            print(m["name"], "is not complete:", len(runs), "of 15")
            continue
        table[m["name"]] = np.array([100 * np.mean([r["per_subject_accuracy"][str(k)] for r in runs if str(k) in r["per_subject_accuracy"]]) for k in ids])
        print(f"{m['name']:20} mean over people {table[m['name']].mean():.1f}, from {table[m['name']].min():.1f} to {table[m['name']].max():.1f}")
    groups = {"all 30": np.ones(30, bool), "16 training": ~np.isin(ids, VALIDATION + TEST), "5 validation": np.isin(ids, VALIDATION), "9 test": np.isin(ids, TEST)}
    rows, ref = [], "qlstm_T16_n6"
    for other in (k for k in table if k != ref and ref in table):
        for group, keep in groups.items():
            d = (table[ref] - table[other])[keep]
            ci = ttest_1samp(d, 0).confidence_interval()
            rows.append([ref, other, group, *(round(float(v), 3) for v in (d.mean(), ci.low, ci.high)), int((d > 0).sum()), len(d)])
            print("QLSTM minus", *rows[-1][1:])
    for file, head, data in (("people", ["person", *table], [[k, *(round(float(v[i]), 3) for v in table.values())] for i, k in enumerate(ids)]),
                             ("differences", ["model", "other", "people", "difference", "low", "high", "model_better", "n"], rows)):
        with open(OUT / f"{file}.csv", "w", newline="") as f:
            csv.writer(f).writerows([head, *data])


if __name__ == "__main__":
    if sys.argv[1] == "one":
        train(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        {"plan": write_plan, "stats": stats}[sys.argv[1]]()
