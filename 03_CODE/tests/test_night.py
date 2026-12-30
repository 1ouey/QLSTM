"""Tests of the QRNN with a scale and of the cross-validation (run: python tests/test_night.py)."""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import cross_validation as cv  # noqa: E402
from loss_gradients import config  # noqa: E402
from src.models.factory import build_model, count_params  # noqa: E402
from src.utils import load_config  # noqa: E402


def test_qrnn_scale():
    for n in (4, 6, 8):
        c = load_config(ROOT / f"configs/qrnn_scale/qrnn_scale_T16_n{n}_lr0.01.yaml")
        q = config("QRNN", n, 16)
        assert c["data"] == q["data"] and c["train"] == q["train"]
        torch.manual_seed(0)
        m = build_model(c)
        torch.manual_seed(0)
        plain = build_model(q)
        assert count_params(m) == 12 * n + 8 and m.scale.item() == 3 and m.bias.item() == 0
        assert all(torch.equal(v, m.state_dict()[k]) for k, v in plain.state_dict().items())        # same random start
        x, h = torch.randn(5, n), torch.rand(5, n)
        assert torch.allclose(m.step(x, h), torch.tanh(3 * plain.step(x, h)), atol=1e-6)


def test_folds():
    plan = json.loads(cv.PLAN.read_text())
    assert sorted(sum(plan["folds"], [])) == list(range(1, 31)) and [len(f) for f in plan["folds"]] == [6] * 5
    assert {m["name"]: m["epochs"] for m in plan["models"]} == {"qlstm_T16_n6": 57, "lstm_T16_n6": 19, "qrnn_T16_n6": 118, "fair_block_T16_n6": 100}


def test_one_run():
    with tempfile.TemporaryDirectory() as d:
        cv.train("lstm_T16_n6", 1, 42, out=Path(d) / "a", epochs=1)
        r = json.loads((Path(d) / "a/metrics.json").read_text())
        with np.load(Path(d) / "a/probabilities.npz") as f:
            assert sorted(set(f["people"].tolist())) == json.loads(cv.PLAN.read_text())["folds"][1]
            assert abs((f["p"].argmax(1) == f["y"]).mean() - r["accuracy"]) < 1e-9
        assert r["n_params"] == 222 and len(r["per_subject_accuracy"]) == 6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
