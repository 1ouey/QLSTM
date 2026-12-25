"""Build a model from the config dict."""
from ..classical.lstm import SmallLSTM
from ..quantum.qlstm_cell import QLSTMClassifier

CIRCUIT_OPTIONS = ("readout", "rot_order", "memory_axis", "entangler", "reupload")
CELL_OPTIONS = CIRCUIT_OPTIONS + ("gate_range", "init_std", "simulator", "angle_map", "angle_scale")


def pick(m: dict, keys) -> dict:
    """The options present in the model config (missing ones keep the cell defaults)."""
    return {k: m[k] for k in keys if k in m}


def build_model(cfg: dict):
    m, d = cfg["model"], cfg["data"]
    if m["type"] == "lstm":
        return SmallLSTM(d["n_features"], m["hidden_size"])
    if m["type"] == "qlstm":
        return QLSTMClassifier(
            input_size=d["n_features"], hidden_size=m["hidden_size"],
            n_qubits=m["n_qubits"], n_layers=m["n_layers"], encoding=m["encoding"],
            device=m.get("device", "default.qubit"), diff_method=m.get("diff_method", "backprop"),
            **pick(m, CELL_OPTIONS))
    raise ValueError(f"unknown model type {m['type']!r}")


def count_params(model) -> int:
    """Trainable parameter count (quantum + classical)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
