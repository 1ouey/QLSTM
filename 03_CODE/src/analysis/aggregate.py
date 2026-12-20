"""Collect results/runs/*/metrics.json into one table (mean ± std over seeds)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def collect(runs_dir, split="val") -> pd.DataFrame:
    """One row per (experiment, seed)."""
    rows = []
    for f in sorted(Path(runs_dir).glob("*/metrics.json")):
        m = json.loads(f.read_text())
        if split not in m:
            continue
        rows.append({"experiment": m["experiment"], "seed": m["seed"], "params": m["n_params"],
                     "acc": m[split]["accuracy"], "f1": m[split]["macro_f1"], "auc": m[split]["auc_ovr"],
                     "secs": m["train_seconds"], "best_epoch": m.get("best_epoch")})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Mean ± population std over seeds per experiment."""
    out = []
    for name, g in df.groupby("experiment", sort=True):
        row = {"experiment": name, "n_seeds": len(g), "params": int(g.params.iloc[0])}
        for k in ("acc", "f1", "auc", "secs"):
            row[k] = f"{g[k].mean():.4f} ± {g[k].std(ddof=0):.4f}" if k != "secs" else f"{g[k].mean():.1f}"
        row["best_epochs"] = ",".join("-" if pd.isna(e) else str(int(e)) for e in g.best_epoch)
        out.append(row)
    return pd.DataFrame(out)


def main(runs_dir="results/runs", split="val"):
    df = collect(runs_dir, split)
    if df.empty:
        print("no runs found")
        return
    table = summarize(df)
    print(table.to_string(index=False))
    name = Path(runs_dir).name
    table.to_csv(Path(runs_dir).parent / (f"summary_{split}.csv" if name == "runs" else f"summary_{name}_{split}.csv"),
                 index=False)


if __name__ == "__main__":
    import sys
    main(*(sys.argv[1:3]))
