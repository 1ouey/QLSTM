"""python scripts/make_final.py   -> configs/final/plan.json : the 27 final models, their number of epochs, and which computer trains what.

Written BEFORE the test people are used. Rules:
- QLSTM (frozen design), QRNN (same circuit), LSTM of similar size; 4, 6, 8 features; 16, 32, 64 steps; 5 seeds. The 16-step results are the main table.
- Trained on the 21 people of the official training set, preprocessing fitted on them, no early stopping.
- Number of epochs = median best epoch of the development runs of the same size (all seeds, half values rounded up).
A size whose development runs are missing has epochs = null and is not trained. The share of the computers is made once and then kept,
so that a computer can fill in the missing epochs itself (python scripts/make_final.py) after the last development runs.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from loss_gradients import config  # noqa: E402

OUT, SEEDS, LSTM = ROOT / "configs/final/plan.json", (42, 7, 123, 2024, 99), {4: 3, 6: 4, 8: 4}
# runs at the same time, slowdown when all of them run, longest run allowed (hours alone; the cloud computer can be reset)
COMPUTERS = {"laptop": (4, 1.4, 9), "pc2": (6, 1.6, 9), "duet": (4, 1.3, 1.2)}
BUSY = 4.7                                                           # hours: the second PC first trains the 5 missing development runs


def development_runs(model, n, steps):
    if model == "LSTM":
        names = [f"runs_lstm_twins/lstm_T{steps}_f{n}_h{LSTM[n]}"]
    elif model == "QRNN":
        names = [f"runs_qrnn/qrnn_new_T{steps}_n{n}"]
    else:
        names = [f"runs_*/qlstm_new_random_T{steps}_n{n}", f"runs_*/qlstm_once_final_T{steps}_n{n}"]
    return sorted(f for name in names for f in (ROOT / "results").glob(f"{name}_lr0.01_s*/metrics.json"))


def main():
    cost = {(r["model"], int(r["size"]), int(r["steps"])): float(r["epoch_s"])
            for r in csv.DictReader(open(ROOT / "results/analysis/cost.csv"))}
    models, runs = [], []
    for steps in (16, 32, 64):
        for n in (4, 6, 8):
            for name in ("QLSTM", "QRNN", "LSTM"):
                c = config(name, n, steps) if name != "LSTM" else yaml.safe_load(
                    (ROOT / f"configs/lstm_twins/lstm_T{steps}_f{n}_h{LSTM[n]}_lr0.01.yaml").read_text())
                files = development_runs(name, n, steps)
                best = [json.loads(f.read_text())["best_epoch"] for f in files]
                for f in files:                                     # the final model is exactly the developed one
                    old = yaml.safe_load((f.parent / "config.yaml").read_text())
                    assert {"final_init": "normal", **old["model"]} == {"final_init": "normal", **c["model"]}, f
                    assert all(old["data"][k] == c["data"][k] for k in ("n_steps", "n_features", "use_pca")), f
                    assert all(old["train"][k] == c["train"][k] for k in ("lr", "weight_decay", "batch_size", "sampler")), f
                epochs = math.floor(np.median(best) + 0.5) if len(best) >= 5 else None
                key = f"{name.lower()}_T{steps}_n{n}"
                models.append({"name": key, "model": c["model"], "n_steps": steps, "n_features": n, "epochs": epochs,
                               "development_best_epochs": sorted(best),
                               "train": {k: c["train"][k] for k in ("lr", "weight_decay", "batch_size")}})
                hours = (epochs or 45) * cost[name, n, steps] * 7352 / 5551 / 3600
                runs += [(hours, key, s) for s in SEEDS]
    slots = [[BUSY if pc == "pc2" else 0.0, pc, slow, limit, []] for pc, (k, slow, limit) in COMPUTERS.items() for _ in range(k)]
    for hours, key, seed in sorted(runs, key=lambda r: -r[0]):       # longest first, to the place where it ends first
        best = min((s for s in slots if hours <= s[3] and not (key.startswith("lstm") and s[1] != "laptop")
                    and not (key == "qlstm_T64_n8" and s[1] != "pc2")), key=lambda s: s[0] + hours * s[2])
        best[0] += hours * best[2]
        best[4].append((hours, key, seed))
    share = {pc: [[k, s] for _, k, s in sorted((r for x in slots if x[1] == pc for r in x[4]), key=lambda r: -r[0])] for pc in COMPUTERS}
    if OUT.exists():
        share = json.loads(OUT.read_text())["share"]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"seeds": SEEDS, "models": models, "share": share}, indent=1))
    print("hours if shared now:", {pc: round(max(x[0] for x in slots if x[1] == pc), 1) for pc in COMPUTERS})
    for m in models:
        print(m["name"], "epochs", m["epochs"], "from", m["development_best_epochs"])
    for pc in COMPUTERS:
        print(pc, len(share[pc]), "runs")


if __name__ == "__main__":
    main()
