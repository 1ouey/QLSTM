"""Run one experiment from a YAML config:  python scripts/run_experiment.py configs/default.yaml"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src.data.har import (load_har_splits, load_har_test, make_loader,  # noqa: E402
                          participant_balanced_sampler)
from src.models.factory import build_model, count_params  # noqa: E402
from src.training.train import fit, metrics, predict  # noqa: E402
from src.utils import load_config, resolve, set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    seed, d, t = cfg["seed"], cfg["data"], cfg["train"]
    set_seed(seed)

    root = resolve(d["root"])
    sp = load_har_splits(root, d["n_steps"], d["n_features"], d["val_size"], d["split_seed"])
    Xtr, ytr, str_ = sp.X_train, sp.y_train, sp.s_train
    if t.get("max_train_samples"):
        k = t["max_train_samples"]
        Xtr, ytr, str_ = Xtr[:k], ytr[:k], str_[:k]
    sampler = participant_balanced_sampler(str_, seed) if t["sampler"] == "participant_balanced" else None
    train_loader = make_loader(Xtr, ytr, t["batch_size"], sampler=sampler, shuffle=True)
    val_loader = make_loader(sp.X_val, sp.y_val, 256)

    model = build_model(cfg)
    n_params = count_params(model)
    print(f"{cfg['experiment']} seed={seed} params={n_params} train={len(ytr)} val={len(sp.y_val)}")
    hist, secs = fit(model, train_loader, val_loader, t["epochs"], t["lr"], t["weight_decay"])

    _, yv, pv = predict(model, val_loader)
    result = {"experiment": cfg["experiment"], "seed": seed, "n_params": n_params,
              "train_seconds": secs, "val": metrics(yv, pv)}
    if cfg["model"]["type"] == "qlstm":
        from src.quantum.circuits import circuit_stats
        m = cfg["model"]
        result["circuit"] = circuit_stats(m["n_qubits"], m["n_layers"], m["encoding"])
    if cfg.get("evaluate_test"):
        Xte, yte, _ = load_har_test(root, sp.preproc)
        _, yt, pt = predict(model, make_loader(Xte, yte, 256))
        result["test"] = metrics(yt, pt)

    out = resolve(cfg["output_dir"]) / f"{cfg['experiment']}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
    shutil.copy(args.config, out / "config.yaml")
    print(f"val acc={result['val']['accuracy']:.4f} f1={result['val']['macro_f1']:.4f} "
          f"time={secs:.1f}s -> {out}")


if __name__ == "__main__":
    main()
