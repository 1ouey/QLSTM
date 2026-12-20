"""Write the classical-LSTM grid configs to configs/grid/ :  python scripts/make_grid.py"""
from pathlib import Path

import yaml

OUT = Path(__file__).resolve().parent.parent / "configs" / "grid"
STEPS = (16, 32, 64)
HIDDEN = (4, 6, 8, 16)          # 4 = main row (PDF-faithful); 6/8/16 = extra capacity rows


def base(name, n_steps, model):
    return {"experiment": name, "seed": 42, "evaluate_test": False,
            "runtime": {"threads": 1, "deterministic": True, "device": "cpu"},
            "data": {"name": "har", "root": "../UCI HAR Dataset", "n_steps": n_steps, "n_features": 4,
                     "use_pca": True, "val_size": 0.2, "split_seed": 42},
            "model": model,
            "train": {"epochs": 300, "patience": 30, "batch_size": 64, "lr": 0.001,
                      "weight_decay": 0.0001, "sampler": "none", "max_train_samples": None},
            "output_dir": "results/runs_v2"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.yaml"):
        f.unlink()
    cfgs = [base("majority", 16, {"type": "majority"})]
    for t in STEPS:
        for h in HIDDEN:
            cfgs.append(base(f"lstm_T{t}_h{h}", t, {"type": "lstm", "hidden_size": h}))
    for c in cfgs:
        (OUT / f"{c['experiment']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    print(f"wrote {len(cfgs)} configs to {OUT}")


if __name__ == "__main__":
    main()
