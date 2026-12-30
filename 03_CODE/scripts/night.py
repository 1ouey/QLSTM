"""Night of Parts B1 and C, 4 runs at once, finished runs are skipped:  python scripts/night.py [--dry-run]
Order: cross-validation of QLSTM, LSTM, QRNN; then the QRNN with a scale (validation people); then the cross-validation of the fair block.
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    plan = json.loads((ROOT / "configs/crossval/plan.json").read_text())
    cv = [(m["name"], f, s) for s in plan["seeds"] for f in range(5) for m in plan["models"]]
    jobs = [(["scripts/cross_validation.py", "one", *map(str, j)], ROOT / "results/crossval/{}_f{}_s{}".format(*j)) for j in cv]
    scale = [(["scripts/run_experiment.py", f"configs/qrnn_scale/qrnn_scale_T16_n{n}_lr0.01.yaml", "--seed", str(s)],
              ROOT / f"results/runs_qrnn_scale/qrnn_scale_T16_n{n}_lr0.01_s{s}") for s in (42, 7, 123, 2024, 99) for n in (8, 6, 4)]
    block = [j for j in jobs if "fair_block" in j[0][2]]
    todo = [j for j in [k for k in jobs if k not in block] + scale + block if not (j[1] / "metrics.json").exists()]
    print(len(todo), "runs to do", flush=True)
    if "--dry-run" in sys.argv:
        return
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

    def run(job):
        start = time.time()
        r = subprocess.run([sys.executable, *job[0]], cwd=ROOT, env=env, capture_output=True, text=True)
        print(time.strftime("%H:%M"), "FAIL" if r.returncode else "ok  ", job[1].name, f"{(time.time() - start) / 60:.0f} min", r.stderr[-500:] if r.returncode else "", flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run, todo))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
