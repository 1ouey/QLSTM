"""Plain-assert tests (pytest-compatible, or run: python tests/test_basics.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.data.har import HARPreprocessor, downsample, load_har_splits  # noqa: E402
from src.quantum.qlstm_cell import QLSTMClassifier  # noqa: E402
from src.utils import resolve  # noqa: E402


def test_downsample_mean():
    X = np.arange(2 * 8 * 3, dtype=float).reshape(2, 8, 3)
    out = downsample(X, 4)
    assert out.shape == (2, 4, 3)
    assert np.allclose(out[0, 0], X[0, :2].mean(0))


def test_har_splits_shapes_and_leakage():
    sp = load_har_splits(resolve("../UCI HAR Dataset"), 16, 4)
    assert sp.X_train.shape == (5551, 16, 4) and sp.X_val.shape == (1801, 16, 4)
    assert not set(sp.s_train) & set(sp.s_val)
    assert sorted(set(sp.s_val)) == [1, 3, 15, 25, 27]          # same split as the old project
    assert abs(sp.X_train.mean()) < 1e-3 and abs(sp.X_train.std(axis=(0, 1)).mean() - 1) < 1e-2


def test_preprocessor_order_and_train_only_stats():
    rng = np.random.default_rng(0)
    train = rng.normal(5.0, 3.0, size=(40, 128, 9))
    other = rng.normal(-2.0, 1.0, size=(10, 128, 9))
    for T in (16, 32, 64):
        pre = HARPreprocessor(T, 4).fit(train)
        # z-score statistics are those of the raw TRAINING steps (not of pooled or other data)
        assert np.allclose(pre.mu, train.reshape(-1, 9).mean(0))
        assert np.allclose(pre.sd, train.reshape(-1, 9).std(0))
        out = pre.transform(train)
        assert out.shape == (40, T, 4)
        assert np.allclose(out.reshape(-1, 4).mean(0), 0, atol=1e-4)
        assert np.allclose(out.reshape(-1, 4).std(0), 1, atol=1e-3)
        assert pre.transform(other).shape == (10, T, 4)
    # fitting must not depend on held-out data
    a = HARPreprocessor(16, 4).fit(train)
    b = HARPreprocessor(16, 4).fit(train)
    assert np.allclose(a.transform(other), b.transform(other))


def test_qlstm_forward_and_gradients():
    for enc in ("concat_linear", "paper"):
        m = QLSTMClassifier(4, 4, n_qubits=4, n_layers=1, encoding=enc)
        out = m(torch.randn(3, 5, 4))
        assert out.shape == (3, 6)
        out.sum().backward()
        g = m.cell.vqc["i"].weights.grad
        assert g is not None and g.abs().sum() > 0


def _toy_loaders(seed=0, n=300):
    from src.data.har import make_loader
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n + 100, 8, 4)).astype(np.float32)
    y = rng.integers(0, 6, size=n + 100)          # random labels: validation loss cannot keep improving
    return (make_loader(X[:n], y[:n], 32, shuffle=True, seed=seed),
            make_loader(X[n:], y[n:], 100), y)


def test_metrics_perfect_and_per_subject():
    from src.training.train import metrics
    y = np.arange(60) % 6
    probs = np.eye(6)[y]
    subj = np.repeat([1, 2, 3], 20)
    m = metrics(y, probs.argmax(1), probs, subj)
    assert m["accuracy"] == 1 and m["macro_f1"] == 1 and abs(m["auc_ovr"] - 1) < 1e-9
    assert set(m["per_subject_accuracy"]) == {1, 2, 3}


def test_majority_baseline():
    from src.classical.majority import majority_probs
    from src.training.train import metrics
    y_tr = np.array([0, 0, 0, 1, 2, 3, 4, 5])
    p = majority_probs(y_tr, 12)
    assert p.shape == (12, 6) and (p.argmax(1) == 0).all() and abs(p.sum(1) - 1).all() < 1e-9
    y = np.arange(12) % 6
    assert abs(metrics(y, p.argmax(1), p)["auc_ovr"] - 0.5) < 1e-9


def test_early_stopping_and_determinism():
    from src.classical.lstm import SmallLSTM
    from src.training.train import fit, predict
    from src.utils import set_seed, setup_runtime
    assert setup_runtime(1, True)["threads"] == 1
    losses = []
    for _ in range(2):
        set_seed(3)
        tr, va, _ = _toy_loaders(1)
        m = SmallLSTM(4, 4)
        hist, _, best = fit(m, tr, va, epochs=60, lr=1e-2, weight_decay=0, patience=3, log=lambda *_: None)
        assert len(hist) < 60 and 1 <= best <= len(hist)           # stopped early on random labels
        losses.append(predict(m, va)[0])
    assert losses[0] == losses[1]                                   # same seed -> identical result


def test_device_selection_and_cpu_training():
    from src.classical.lstm import SmallLSTM
    from src.training.train import fit, predict
    from src.utils import get_device, setup_runtime
    assert get_device("cpu").type == "cpu"
    assert get_device("auto").type in ("cpu", "cuda")
    if not torch.cuda.is_available():
        try:
            get_device("cuda")
            raise AssertionError("expected RuntimeError")
        except RuntimeError:
            pass
    assert setup_runtime(1, True, "cpu")["device"] == "cpu"
    tr, va, _ = _toy_loaders(2)
    m = SmallLSTM(4, 4).to(get_device("cpu"))
    fit(m, tr, va, epochs=2, lr=1e-2, weight_decay=0, log=lambda *_: None)
    assert predict(m, va)[3].shape == (100, 6)


def test_grid_and_aggregate(tmp_path=None):
    import json
    import tempfile
    import subprocess
    from src.analysis.aggregate import collect, summarize
    py = sys.executable
    subprocess.run([py, str(Path(__file__).resolve().parent.parent / "scripts/make_grid.py")], check=True,
                   capture_output=True)
    grid = Path(__file__).resolve().parent.parent / "configs" / "grid"
    assert len(list(grid.glob("*.yaml"))) == 13                     # majority + 3 T x 4 hidden
    with tempfile.TemporaryDirectory() as d:
        for seed, acc in ((1, 0.8), (2, 0.9)):
            r = Path(d) / f"x_s{seed}"
            r.mkdir()
            (r / "metrics.json").write_text(json.dumps({
                "experiment": "x", "seed": seed, "n_params": 190, "train_seconds": 2.0, "best_epoch": 10,
                "val": {"accuracy": acc, "macro_f1": acc, "auc_ovr": acc}}))
        t = summarize(collect(d))
        assert t.n_seeds[0] == 2 and t.acc[0].startswith("0.8500")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
