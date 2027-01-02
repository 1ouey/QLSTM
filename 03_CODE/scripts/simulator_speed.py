"""Seconds per training batch of the frozen QLSTM (64 random windows, T=16, forward + backward, 1 thread): PennyLane against statevector.py.
python scripts/simulator_speed.py   (from 03_CODE; prints only)"""
import sys
import time

import torch
sys.path[:0] = ["scripts", "."]
from loss_gradients import build_model, config  # noqa: E402
torch.set_num_threads(1)
for n in (4,6,8):
    r={}
    for sim,reps in (("pennylane",4),("statevector",8)):
        c=config("QLSTM",n,16); c["model"]["simulator"]=sim
        torch.manual_seed(0); m=build_model(c); x=torch.randn(64,16,n); y=torch.randint(0,6,(64,)); ts=[]
        for _ in range(reps):
            t=time.perf_counter(); m.zero_grad(); torch.nn.functional.cross_entropy(m(x),y).backward(); ts.append(time.perf_counter()-t)
        r[sim]=sorted(ts)[len(ts)//2]
    print(n,{k:round(v,3) for k,v in r.items()}, round(r["pennylane"]/r["statevector"],1),flush=True)
