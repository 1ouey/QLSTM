"""python ibm/export_model.py [4 | 6 | 8]   -> results/ibm/input.npz (4 qubits) or input_n6.npz, input_n8.npz: all that the IBM script needs, without PyTorch.

Model: frozen QLSTM, 16 steps; of the trained seeds the one with the validation accuracy closest to their mean (not the best one).
Recordings: 20 validation windows, drawn with a fixed random seed, taken from the six classes in turn. The test people are not used.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data.har import load_har_splits  # noqa: E402
from src.models.factory import build_model  # noqa: E402
from src.quantum.statevector import StatevectorVQC  # noqa: E402
from src.utils import load_config  # noqa: E402

GATES, N = "ifoc", 20
n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
runs = sorted((ROOT / "results").glob("runs_qlstm_combos/qlstm_once_final_T16_n4_lr0.01_s*" if n == 4 else
                                      f"runs_qlstm_sizes/qlstm_new_random_T16_n{n}_lr0.01_s*"))
acc = np.array([json.loads((r / "metrics.json").read_text())["val"]["accuracy"] for r in runs])
run = runs[int(np.abs(acc - acc.mean()).argmin())]
c = load_config(str(run / "config.yaml"))
d = c["data"]
s = load_har_splits(ROOT / d["root"], d["n_steps"], d["n_features"], d["val_size"], d["split_seed"], d["use_pca"])
rng = np.random.default_rng(0)
per_class = [rng.permutation(np.flatnonzero(s.y_val == k)) for k in range(6)]
rows = np.array([per_class[i % 6][i // 6] for i in range(N)])

model = build_model(c)
model.load_state_dict(torch.load(run / "model.pt", weights_only=True))
cell, x = model.cell, torch.as_tensor(s.X_val[rows])
h = mem = torch.zeros(N, n)
z_all, h_all = [], [h]
with torch.no_grad():
    for t in range(x.shape[1]):
        angles = torch.atan(torch.cat([x[:, t], h], -1))
        z_all.append(torch.stack(StatevectorVQC.run_all([cell.vqc[g] for g in GATES], [angles] * 4), 1))
        h, mem = cell(x[:, t], (h, mem))
        h_all.append(h)
    out = model(x)
assert torch.allclose(out, model.head(h))
(ROOT / "results/ibm").mkdir(exist_ok=True)
np.savez(ROOT / "results/ibm" / ("input.npz" if n == 4 else f"input_n{n}.npz"), run=run.name, rows=rows, x=x.numpy(), y=s.y_val[rows],
         weights=np.stack([cell.vqc[g].weights.detach().numpy() for g in GATES]),
         scale=[cell.scale[g].item() for g in "ifo"], bias=[cell.bias[g].item() for g in "ifo"],
         head_w=model.head.weight.detach().numpy(), head_b=model.head.bias.detach().numpy(),
         z=torch.stack(z_all, 1).numpy(), h=torch.stack(h_all, 1).numpy(), logits=out.numpy())
print(run.name, f"accuracy {100 * acc[runs.index(run)]:.2f}, mean of the seeds {100 * acc.mean():.2f}")
print("right without noise:", int((out.argmax(1).numpy() == s.y_val[rows]).sum()), "of", N, "| classes", s.y_val[rows].tolist())
