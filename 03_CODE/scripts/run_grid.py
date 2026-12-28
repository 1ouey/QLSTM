"""Run grid configs x seeds, max 4 processes at once, skipping finished runs.

    python scripts/run_grid.py [--dir grid] [--pattern 'lstm_T16*'] [--seeds 42 7 123] [--jobs 4] [--dry-run]
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.utils import load_config, resolve  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="grid", help="folder under configs/")
    ap.add_argument("--pattern", nargs="+", default=["*"], help="one or more, run in this order")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123, 2024, 99])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    todo = []
    folder = ROOT / "configs" / a.dir
    for cfg_path in dict.fromkeys(f for p in a.pattern for f in sorted(folder.glob(f"{p}.yaml"))):
        cfg = load_config(cfg_path)
        # majority baseline has no randomness: one seed is enough
        for s in ([a.seeds[0]] if cfg["model"]["type"] == "majority" else a.seeds):
            out = resolve(cfg["output_dir"]) / f"{cfg['experiment']}_s{s}" / "metrics.json"
            if not out.exists():
                todo.append((cfg_path, s))
    print(f"{len(todo)} runs to do")
    if a.dry_run:
        for c, s in todo:
            print(" ", c.name, s)
        return

    def run(job):
        c, s = job
        r = subprocess.run([sys.executable, str(ROOT / "scripts/run_experiment.py"), str(c), "--seed", str(s)],
                           env=env, capture_output=True, text=True)
        print(("ok  " if r.returncode == 0 else "FAIL"), c.stem, s, flush=True)
        if r.returncode:
            print(r.stderr[-600:])

    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(run, todo))


if __name__ == "__main__":
    main()
