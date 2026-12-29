"""python tests/test_final.py : the last training and the final test, checked without reading the test people."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import final_test  # noqa: E402
import final_train  # noqa: E402
from src.data import har  # noqa: E402
from src.models.factory import build_model  # noqa: E402

real = har._load_split


def guarded(root, split):
    assert split == "train", "the test people must not be read"
    return real(root, split)


har._load_split = final_test._load_split = guarded


def test_plan_is_complete():
    p = final_train.plan()
    runs = {(m["name"], s) for m in p["models"] for s in p["seeds"]}
    shared = [tuple(r) for share in p["share"].values() for r in share]
    assert len(runs) == 135 and len(shared) == 135 and set(shared) == runs
    assert all(m["epochs"] is None or 1 <= m["epochs"] <= 300 for m in p["models"])


def test_training_and_saved_preprocessing():
    X, y, _ = real(ROOT.parent / "UCI HAR Dataset", "train")
    for name in ("qlstm_T16_n4", "qrnn_T16_n6", "lstm_T32_n8"):
        m = next(m for m in final_train.plan()["models"] if m["name"] == name)
        with tempfile.TemporaryDirectory() as d:
            for k in "ab":
                final_train.train(m, 7, Path(d) / k, epochs=2, limit=640)
            a, b = (final_test.probabilities(m, Path(d) / k, X[:300]) for k in "ab")
            assert np.array_equal(a, b)                                 # same seed, same model
            pre = har.HARPreprocessor(m["n_steps"], m["n_features"], True).fit(X)
            model = build_model({"model": m["model"], "data": {"n_features": m["n_features"], "n_steps": m["n_steps"]}})
            model.load_state_dict(torch.load(Path(d) / "a/model.pt", weights_only=True))
            direct = torch.softmax(model(torch.as_tensor(pre.transform(X[:300]))), 1).detach().numpy()
            assert np.allclose(a, direct, atol=1e-4)                    # saved preprocessing + saved weights = the trained model
            loss = np.genfromtxt(Path(d) / "a/history.csv", delimiter=",", names=True)["train_loss"]
            print("     ", name, "loss", loss.round(3), "right", round(float((a.argmax(1) == y[:300]).mean()), 2))
            assert loss[1] < loss[0]
            with np.load(Path(d) / "a/preprocessing.npz") as f:         # closed again: Windows cannot delete an open file
                p = dict(f)
            x = har.downsample((X[:9] - p["mu"]) / p["sd"], m["n_steps"])
            assert np.allclose(((x - p["mean"]) @ p["components"].T - p["pmu"]) / p["psd"], pre.transform(X[:9]), atol=1e-5)


def test_final_test_refuses_missing_models():
    try:
        final_test.main()
    except SystemExit as e:
        assert "missing" in str(e) or "already" in str(e) or "Add --i-am-sure" in str(e)
    else:
        raise AssertionError("the final test must refuse")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok  ", name)
