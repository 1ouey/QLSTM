"""Time training steps on CPU vs CUDA (a few batches, random data, no results produced).

    python scripts/benchmark_device.py --device cpu  --batch 64 256 1024
    python scripts/benchmark_device.py --device cuda --batch 64 256 1024
Prints seconds per batch and the extrapolated seconds for one full HAR epoch (5,551 sequences).
Run both devices on the SAME machine and compare; do not compare timings across machines.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402
from torch import nn  # noqa: E402

from src.models.factory import build_model  # noqa: E402
from src.utils import get_device, set_seed, setup_runtime, sync  # noqa: E402

N_TRAIN = 5551


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model", default="qlstm", choices=["qlstm", "lstm"])
    ap.add_argument("--qubits", type=int, default=4)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--encoding", default="paper", choices=["paper", "concat_linear"])
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--batch", type=int, nargs="+", default=[64, 256, 1024])
    ap.add_argument("--n-batches", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    info = setup_runtime(a.threads, deterministic=False, device=a.device)
    dev = get_device(a.device)
    print(info)
    n = a.qubits
    cfg = {"data": {"n_features": n}, "model": {"type": a.model, "hidden_size": n, "n_qubits": n,
                                                 "n_layers": a.layers, "encoding": a.encoding}}
    set_seed(0)
    model = build_model(cfg).to(dev)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    ce = nn.CrossEntropyLoss()
    for b in a.batch:
        x = torch.randn(b, a.steps, n, device=dev)
        y = torch.randint(0, 6, (b,), device=dev)

        def step():
            opt.zero_grad()
            ce(model(x), y).backward()
            opt.step()
        step()                      # warm-up (graph / kernel setup)
        sync(dev)
        t0 = time.perf_counter()
        for _ in range(a.n_batches):
            step()
        sync(dev)
        per = (time.perf_counter() - t0) / a.n_batches
        print(f"{a.model} {a.encoding} q={n} L={a.layers} T={a.steps} batch={b:5d}: "
              f"{per:7.3f} s/batch  ->  ~{per * N_TRAIN / b:6.1f} s per full epoch")


if __name__ == "__main__":
    main()
