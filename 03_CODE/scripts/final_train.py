"""Last training of the final models on the 21 training + validation people (configs/final/plan.json).  The test people are never read here.

python scripts/final_train.py laptop | pc2 | duet [--jobs 4] [--dry-run]   the share of that computer; finished runs are skipped
python scripts/final_train.py one NAME SEED                                one run
Every run: results/final/NAME_sSEED/ with model.pt, preprocessing.npz, history.csv, metrics.json. final.zip in the main folder is rewritten after each run.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT, ZIP = ROOT / "results/final", ROOT.parent / "final.zip"


def plan():
    return json.loads((ROOT / "configs/final/plan.json").read_text())


def train(m, seed, out, epochs=None, limit=None):
    import numpy as np
    import torch

    from src.data.har import HARPreprocessor, _load_split, make_loader
    from src.models.factory import build_model, count_params
    from src.utils import setup_runtime, set_seed
    epochs = epochs or m["epochs"]
    if not epochs:
        raise SystemExit(f"{m['name']}: the number of epochs is not fixed yet")
    runtime = setup_runtime(1, True, "cpu")
    set_seed(seed)
    X, y, people = _load_split(ROOT.parent / "UCI HAR Dataset", "train")
    assert len(np.unique(people)) == 21 and len(y) == 7352
    pre = HARPreprocessor(m["n_steps"], m["n_features"], True).fit(X)
    x = pre.transform(X)[:limit]
    loader = make_loader(x, y[:limit], m["train"]["batch_size"], shuffle=True, seed=seed)
    model = build_model({"model": m["model"], "data": {"n_features": m["n_features"], "n_steps": m["n_steps"]}})
    opt = torch.optim.Adam(model.parameters(), lr=m["train"]["lr"], weight_decay=m["train"]["weight_decay"])
    history, start = [], time.perf_counter()
    for epoch in range(1, epochs + 1):
        total = right = 0
        model.train()
        for a, b in loader:
            opt.zero_grad()
            scores = model(a)
            loss = torch.nn.functional.cross_entropy(scores, b)
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
            right += (scores.argmax(1) == b).sum().item()
        history.append((epoch, total / len(x), right / len(x)))
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    np.savez(out / "preprocessing.npz", mu=pre.mu, sd=pre.sd, mean=pre.pca.mean_, components=pre.pca.components_, pmu=pre.pmu, psd=pre.psd)
    with open(out / "history.csv", "w", newline="") as f:
        csv.writer(f).writerows([("epoch", "train_loss", "train_accuracy"), *history])
    (out / "metrics.json").write_text(json.dumps({
        "name": m["name"], "seed": seed, "epochs": epochs, "n_params": count_params(model), "train_seconds": time.perf_counter() - start,
        "train_loss": history[-1][1], "train_accuracy": history[-1][2], "windows": len(x), "runtime": runtime}, indent=1))


def pack():
    tmp = ZIP.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        done = sorted(OUT.glob("*/metrics.json"))
        for f in done:
            for g in sorted(f.parent.iterdir()):
                z.write(g, g.relative_to(ROOT))
    tmp.replace(ZIP)
    return len(done)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["laptop", "pc2", "duet", "one"])
    p.add_argument("run", nargs="*")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    models = {m["name"]: m for m in plan()["models"]}
    if a.what == "one":
        name, seed = a.run[0], int(a.run[1])
        return train(models[name], seed, OUT / f"{name}_s{seed}")
    todo = [(n, s) for n, s in plan()["share"][a.what] if not (OUT / f"{n}_s{s}/metrics.json").exists()]
    wait = [r for r in todo if not models[r[0]]["epochs"]]
    todo = [r for r in todo if models[r[0]]["epochs"]]
    print(len(todo), "runs to do,", len(wait), "wait for their number of epochs", flush=True)
    if a.dry_run:
        return print("\n".join(f"  {n} {s}" for n, s in todo))
    env, running = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"), {}
    while todo or running:
        for r, q in list(running.items()):
            if q.poll() is not None:
                text = q.stdout.read().strip()
                print(time.strftime("%H:%M"), "ok  " if q.returncode == 0 else "FAIL", *r, "| runs in final.zip:", pack(),
                      "" if q.returncode == 0 else text[-600:], flush=True)
                del running[r]
        while todo and len(running) < a.jobs:
            r = todo.pop(0)
            running[r] = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "one", r[0], str(r[1])], cwd=ROOT, env=env,
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        time.sleep(3)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
