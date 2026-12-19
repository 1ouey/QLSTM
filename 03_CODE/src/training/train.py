"""Training loop (Adam + cross-entropy) and evaluation metrics."""
import copy
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn


@torch.no_grad()
def predict(model, loader):
    """Return (loss, y_true, y_pred) over a loader."""
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="sum")
    loss, ys, ps = 0.0, [], []
    for x, y in loader:
        out = model(x)
        loss += ce(out, y).item()
        ys.append(y.numpy())
        ps.append(out.argmax(1).numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return loss / len(y), y, p


def metrics(y, p) -> dict:
    """Accuracy, macro-F1 and confusion matrix."""
    return {"accuracy": float(accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, average="macro")),
            "confusion": confusion_matrix(y, p, labels=range(6)).tolist()}


def fit(model, train_loader, val_loader, epochs, lr, weight_decay, log=print):
    """Train; keep the best-validation-loss weights. Returns (history, train_seconds)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    ce = nn.CrossEntropyLoss()
    hist, best, best_state = [], float("inf"), None
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        te = time.perf_counter()
        tot, n = 0.0, 0
        for x, y in train_loader:
            opt.zero_grad()
            loss = ce(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        vl, yv, pv = predict(model, val_loader)
        row = {"epoch": ep, "train_loss": tot / n, "val_loss": vl,
               "val_acc": float(accuracy_score(yv, pv)), "epoch_seconds": time.perf_counter() - te}
        hist.append(row)
        if vl < best:
            best, best_state = vl, copy.deepcopy(model.state_dict())
        log(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
    model.load_state_dict(best_state)
    return hist, time.perf_counter() - t0
