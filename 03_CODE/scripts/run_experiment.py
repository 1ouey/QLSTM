"""Run one experiment from a YAML config:  python scripts/run_experiment.py configs/xxx.yaml [--seed S]"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.classical.majority import majority_probs  # noqa: E402
from src.data.har import (load_har_splits, load_har_test, make_loader,  # noqa: E402
                          participant_balanced_sampler)
from src.models.factory import CIRCUIT_OPTIONS, build_model, count_params, pick  # noqa: E402
from src.training.train import fit, metrics, predict  # noqa: E402
from src.utils import get_device, load_config, resolve, set_seed, setup_runtime  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default=None, help="cpu | cuda | auto (overrides runtime.device)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    seed, d, t = cfg["seed"], cfg["data"], cfg["train"]
    rt = cfg.get("runtime", {})
    device = args.device or rt.get("device", "cpu")
    runtime = setup_runtime(rt.get("threads", 1), rt.get("deterministic", True), device)
    dev = get_device(device)
    set_seed(seed)

    root = resolve(d["root"])
    sp = load_har_splits(root, d["n_steps"], d["n_features"], d["val_size"], d["split_seed"],
                         d.get("use_pca", True), d.get("inner_split"))
    out = resolve(cfg["output_dir"]) / f"{cfg['experiment']}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    result = {"experiment": cfg["experiment"], "seed": seed, "runtime": runtime,
              "data": {"n_steps": d["n_steps"], "n_features": sp.X_train.shape[-1]}}

    if cfg["model"]["type"] == "majority":
        eval_sets = {"val": (sp.y_val, sp.s_val, len(sp.y_val))}
        probs = {"val": majority_probs(sp.y_train, len(sp.y_val))}
        result.update(n_params=0, train_seconds=0.0, best_epoch=None)
        for name, (y, s, _) in eval_sets.items():
            result[name] = metrics(y, probs[name].argmax(1), probs[name], s)
        if cfg.get("evaluate_test"):
            _, yte, ste = load_har_test(root, sp.preproc)
            pt = majority_probs(sp.y_train, len(yte))
            result["test"] = metrics(yte, pt.argmax(1), pt, ste)
        hist = []
    else:
        sampler = (participant_balanced_sampler(sp.s_train, seed)
                   if t.get("sampler", "none") == "participant_balanced" else None)
        train_loader = make_loader(sp.X_train, sp.y_train, t["batch_size"], sampler=sampler,
                                   shuffle=True, seed=seed)
        val_loader = make_loader(sp.X_val, sp.y_val, 256)
        model = build_model(cfg).to(dev)
        n_params = count_params(model)
        print(f"{cfg['experiment']} seed={seed} params={n_params} train={len(sp.y_train)} val={len(sp.y_val)}")
        hist, secs, best_epoch = fit(model, train_loader, val_loader, t["epochs"], t["lr"],
                                     t["weight_decay"], patience=t.get("patience"))
        torch.save(model.state_dict(), out / "model.pt")      # best-validation-loss weights
        _, yv, pv, prv = predict(model, val_loader)
        result.update(n_params=n_params, train_seconds=secs, best_epoch=best_epoch,
                      epochs_run=len(hist), val=metrics(yv, pv, prv, sp.s_val))
        if cfg["model"]["type"] in ("qlstm", "qrnn") and cfg["model"].get("simulator") != "classical":
            from src.quantum.circuits import circuit_stats
            m = cfg["model"]
            result["simulator"] = m.get("simulator", "pennylane")
            result["circuit"] = circuit_stats(m["n_qubits"], m["n_layers"], m.get("encoding", "paper"),
                                              **pick(m, CIRCUIT_OPTIONS))
        if cfg.get("evaluate_test"):
            assert d.get("inner_split") is None, "inner_split is for screening only"
            Xte, yte, ste = load_har_test(root, sp.preproc)
            _, yt, pt, prt = predict(model, make_loader(Xte, yte, 256))
            result["test"] = metrics(yt, pt, prt, ste)

    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
    shutil.copy(args.config, out / "config.yaml")
    v = result["val"]
    print(f"val acc={v['accuracy']:.4f} f1={v['macro_f1']:.4f} auc={v['auc_ovr']:.4f} "
          f"time={result['train_seconds']:.1f}s -> {out}")


if __name__ == "__main__":
    main()
