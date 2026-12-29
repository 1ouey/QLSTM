"""THE FINAL TEST: the 135 final models on the 9 test people, once.   python scripts/final_test.py --i-am-sure   (laptop only)

Refuses to start if a run is missing or if the test was already done. Saves the class probabilities of every model for every window
(results/final_test/probabilities.npz) and the scores (scores.csv): all statistics and figures are made from these files.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from final_train import plan  # noqa: E402
from src.data.har import _load_split, downsample  # noqa: E402
from src.models.factory import build_model  # noqa: E402
from src.training.train import metrics  # noqa: E402


def probabilities(m, folder, X_raw):
    """Class probabilities of a trained final model, with the preprocessing saved by its training."""
    with np.load(folder / "preprocessing.npz") as f:
        p = dict(f)
    x = downsample((X_raw - p["mu"]) / p["sd"], m["n_steps"])
    x = ((x - p["mean"]) @ p["components"].T - p["pmu"]) / p["psd"]
    model = build_model({"model": m["model"], "data": {"n_features": m["n_features"], "n_steps": m["n_steps"]}})
    model.load_state_dict(torch.load(folder / "model.pt", weights_only=True))
    model.eval()
    with torch.no_grad():
        return torch.cat([torch.softmax(model(b), 1) for b in torch.as_tensor(x.astype(np.float32)).split(256)]).numpy()


def main():
    out, final, rules = ROOT / "results/final_test", ROOT / "results/final", plan()
    runs = [(m, s) for m in rules["models"] for s in rules["seeds"]]
    missing = [f"{m['name']}_s{s}" for m, s in runs if not (final / f"{m['name']}_s{s}/metrics.json").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(runs)} final models are missing, for example {missing[:3]}. The test people were not read.")
    for m, s in runs:
        assert json.loads((final / f"{m['name']}_s{s}/metrics.json").read_text())["epochs"] == m["epochs"], m["name"]
    if out.exists():
        raise SystemExit("The final test was already done: results/final_test exists.")
    if "--i-am-sure" not in sys.argv:
        raise SystemExit("All models are ready. Add --i-am-sure to use the test people, once.")
    X, y, people = _load_split(ROOT.parent / "UCI HAR Dataset", "test")
    assert len(np.unique(people)) == 9 and len(y) == 2947
    out.mkdir()
    all_p, rows = {}, []
    for m, s in runs:
        p = probabilities(m, final / f"{m['name']}_s{s}", X)
        r = metrics(y, p.argmax(1), p, people)
        all_p[f"{m['name']}_s{s}"] = p
        rows.append([m["name"], s, r["accuracy"], r["macro_f1"], r["auc_ovr"]])
        print(m["name"], s, round(100 * r["accuracy"], 2), flush=True)
    np.savez_compressed(out / "probabilities.npz", y=y, people=people, **all_p)
    with open(out / "scores.csv", "w", newline="") as f:
        csv.writer(f).writerows([("name", "seed", "accuracy", "macro_f1", "auc_ovr"), *rows])


if __name__ == "__main__":
    main()
