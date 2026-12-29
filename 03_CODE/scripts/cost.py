"""python scripts/cost.py   -> results/analysis/cost.csv : circuit size and time of the final models. Run it alone on the laptop, plugged in.

Time: 1 CPU thread, batches of 64 random windows (the time does not depend on the values), forward + backward + Adam step, median over the batches.
epoch_s = time of the 87 batches of an epoch (5,551 training windows). predict_ms = forward only, per window, in batches of 64.
Circuit: one gate circuit as written (depth, CNOTs) and translated for an IBM Heron computer (two-qubit gates and depth on a line of qubits).
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from loss_gradients import config  # noqa: E402
from src.models.factory import build_model  # noqa: E402

BATCHES, SIZES, STEPS = 87, (4, 6, 8), (16, 32, 64)
LSTM = {4: 3, 6: 4, 8: 4}                                            # hidden size of the LSTM of similar size


def timing(c, n, steps, seconds=8):
    torch.manual_seed(0)
    model = build_model(c)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    x, y = torch.randn(64, steps, n), torch.randint(0, 6, (64,))
    train, predict = [], []
    stop = time.perf_counter() + seconds
    while len(train) < 6 or (time.perf_counter() < stop and len(train) < 200):
        t = time.perf_counter()
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
        train.append(time.perf_counter() - t)
    with torch.no_grad():
        for _ in range(6):
            t = time.perf_counter()
            model(x)
            predict.append(time.perf_counter() - t)
    return sum(p.numel() for p in model.parameters()), np.median(train[1:]), np.median(predict[1:])


def circuit_size(n):
    from qiskit import QuantumCircuit, generate_preset_pass_manager
    from qiskit_ibm_runtime.fake_provider import FakeFez
    rng, qc = np.random.default_rng(0), QuantumCircuit(n)
    for layer in range(3):
        for q in range(n):
            if layer == 0:
                qc.ry(rng.uniform(-1, 1), q)
                qc.rx(rng.uniform(-1, 1), q)
            qc.rz(rng.normal(), q)
            qc.ry(rng.normal(), q)
        if layer < 2:
            for q in range(n - 1):
                qc.cx(q, q + 1)
    real = generate_preset_pass_manager(optimization_level=3, backend=FakeFez(), seed_transpiler=0).run(qc)
    return qc.depth(), qc.count_ops()["cx"], real.depth(lambda i: i.operation.name != "barrier"), real.count_ops()["cz"]


def main():
    torch.set_num_threads(1)
    rows = []
    for steps in STEPS:
        for n in SIZES:
            lstm = yaml.safe_load((ROOT / f"configs/lstm_twins/lstm_T{steps}_f{n}_h{LSTM[n]}_lr0.01.yaml").read_text())
            for name, c in (("LSTM", lstm), ("QRNN", config("QRNN", n, steps)), ("QLSTM", config("QLSTM", n, steps))):
                params, train, predict = timing(c, n, steps)
                size = circuit_size(n) if name != "LSTM" else ("", "", "", "")
                per_window = {"LSTM": 0, "QRNN": steps, "QLSTM": 4 * steps}[name]
                rows.append([name, n, steps, params, round(BATCHES * train, 2), round(1000 * predict / 64, 3), per_window, *size])
                print(*rows[-1], flush=True)
    with open(ROOT / "results/analysis/cost.csv", "w", newline="") as f:
        csv.writer(f).writerows([["model", "size", "steps", "params", "epoch_s", "predict_ms", "circuits_per_window", "depth", "cnots",
                                  "depth_ibm", "cz_ibm"], *rows])


if __name__ == "__main__":
    main()
