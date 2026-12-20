"""Training loop (Adam + cross-entropy, early stopping) and evaluation metrics."""
import copy
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch import nn

from ..utils import sync

N_CLASSES = 6


@torch.no_grad()
def predict(model, loader):
    """Return (loss, y_true, y_pred, probs) over a loader (order preserved if not shuffled)."""
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="sum")
    dev = next(model.parameters()).device
    loss, ys, ps = 0.0, [], []
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        out = model(x)
        loss += ce(out, y).item()
        ys.append(y.cpu().numpy())
        ps.append(torch.softmax(out, 1).cpu().numpy())
    y, probs = np.concatenate(ys), np.concatenate(ps)
    return loss / len(y), y, probs.argmax(1), probs


def metrics(y, pred, probs, subjects=None) -> dict:
    """Accuracy, macro-F1, one-vs-rest macro AUC, confusion matrix, per-subject accuracy."""
    labels = list(range(N_CLASSES))
    out = {"accuracy": float(accuracy_score(y, pred)),
           "macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
           "auc_ovr": float(roc_auc_score(y, probs, multi_class="ovr", average="macro", labels=labels)),
           "confusion": confusion_matrix(y, pred, labels=labels).tolist()}
    if subjects is not None:
        out["per_subject_accuracy"] = {int(s): float((pred[subjects == s] == y[subjects == s]).mean())
                                       for s in np.unique(subjects)}
    return out


def fit(model, train_loader, val_loader, epochs, lr, weight_decay, patience=None, log=print):
    """Train with Adam + cross-entropy; keep the best-validation-loss weights.

    Stops early if validation loss does not improve for `patience` epochs.
    Returns (history, seconds, best_epoch).
    """
    dev = next(model.parameters()).device
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    ce = nn.CrossEntropyLoss()
    hist, best, best_state, best_epoch, bad = [], float("inf"), None, 0, 0
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        te = time.perf_counter()
        tot, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = ce(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        vl, yv, pv, _ = predict(model, val_loader)
        sync(dev)
        row = {"epoch": ep, "train_loss": tot / n, "val_loss": vl,
               "val_acc": float(accuracy_score(yv, pv)), "epoch_seconds": time.perf_counter() - te}
        hist.append(row)
        if vl < best:
            best, best_state, best_epoch, bad = vl, copy.deepcopy(model.state_dict()), ep, 0
        else:
            bad += 1
        log(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        if patience is not None and bad >= patience:
            log(f"early stop at epoch {ep} (best epoch {best_epoch})")
            break
    model.load_state_dict(best_state)
    return hist, time.perf_counter() - t0, best_epoch
