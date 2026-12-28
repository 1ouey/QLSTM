"""python scripts/remote_job.py check   -> repeats one short LSTM run and compares it with the known result
python scripts/remote_job.py 4 | 6 | 8 -> QRNN, 64 time steps, 4, 6 or 8 qubits, 5 seeds, 4 runs at once. Finished runs are skipped.
For a computer without access to the repository (02_DOCUMENTATION/REMOTE_JOB.md): after every finished run the QRNN results with
64 steps are packed again into results.zip, in the main folder of the project."""
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
RES, ZIP = ROOT / "results", ROOT.parent / "results.zip"
ENV = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
SEEDS = (42, 7, 123, 2024, 99)


def start(cfg, seed):
    return subprocess.Popen([sys.executable, "scripts/run_experiment.py", str(cfg), "--seed", str(seed)], cwd=ROOT, env=ENV,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def pack():
    tmp = ZIP.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        done = sorted(RES.glob("runs_qrnn/qrnn_new_T64_*/metrics.json"))
        for m in done:
            for f in sorted(m.parent.iterdir()):
                z.write(f, f.relative_to(ROOT))
    tmp.replace(ZIP)
    return len(done)


def main():
    what = sys.argv[1]
    if what == "check":
        c = yaml.safe_load((ROOT / "configs/lstm_twins/lstm_T16_f4_h3_lr0.01.yaml").read_text())
        tmp = Path(tempfile.mkdtemp())
        c["output_dir"] = str(tmp)                                   # the known result in results/ is not touched
        (tmp / "check.yaml").write_text(yaml.safe_dump(c))
        p = start(tmp / "check.yaml", 42)
        out = p.communicate()[0]
        if p.returncode:
            sys.exit("CHECK FAILED\n" + out)
        a = json.loads((tmp / "lstm_T16_f4_h3_lr0.01_s42/metrics.json").read_text())["val"]["accuracy"] * 100
        print(f"accuracy {a:.2f}, expected 85.06:", "CHECK OK" if abs(a - 85.06) < 1 else "CHECK DIFFERENT, stop and report")
        return
    cfg = f"configs/qrnn/qrnn_new_T64_n{int(what)}_lr0.01.yaml"
    todo = [s for s in SEEDS if not (RES / f"runs_qrnn/qrnn_new_T64_n{what}_lr0.01_s{s}/metrics.json").exists()]
    run = {}
    while todo or run:
        for s, p in list(run.items()):
            if p.poll() is not None:
                last = (p.stdout.read().strip().splitlines() or [""])[-1]
                print(time.strftime("%H:%M"), "ok" if p.returncode == 0 else "FAIL", f"{what} qubits, seed {s}:", last, "| runs in results.zip:", pack(), flush=True)
                del run[s]
        while todo and len(run) < 4:
            s = todo.pop(0)
            run[s] = start(cfg, s)
            print(time.strftime("%H:%M"), "started", f"{what} qubits, seed {s}", flush=True)
        time.sleep(5)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
