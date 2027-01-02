"""Load a trained QLSTM and classify the validation windows, no training:  python scripts/example.py   (from 03_CODE)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from src.data.har import CLASSES, load_har_splits
from src.models.factory import build_model
from src.utils import load_config

run = "results/runs_qlstm_sizes/qlstm_new_random_T16_n6_lr0.01_s42"
cfg = load_config(run + "/config.yaml")
d = cfg["data"]
data = load_har_splits("../UCI HAR Dataset", d["n_steps"], d["n_features"], d["val_size"], d["split_seed"])
model = build_model(cfg)
model.load_state_dict(torch.load(run + "/model.pt", weights_only=True))
with torch.no_grad():
    scores = model(torch.as_tensor(data.X_val))
print("accuracy", (scores.argmax(1).numpy() == data.y_val).mean())
print("first window:", CLASSES[scores[0].argmax()], "- true:", CLASSES[data.y_val[0]])
