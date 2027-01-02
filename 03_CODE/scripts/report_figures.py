"""python scripts/report_figures.py [name ...]  -> 01_REPORT/figures/ : the figures of the report, drawn from the result files.

Validation people, except final() and confusion_test(), which read the saved scores of the final test.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RES, OUT = ROOT / "results", ROOT.parent / "01_REPORT/figures"
BLUE, ORANGE, GREEN, INK, GREY = "#08519c", "#d95f0e", "#1b9e77", "#222222", "#8a8a8a"
CLASSES = ["walking", "upstairs", "downstairs", "sitting", "standing", "laying"]
HIDDEN = {4: 3, 6: 4, 8: 4}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "savefig.dpi": 200})


def runs(model, n, steps):
    names = {"QLSTM": [f"runs_*/qlstm_new_random_T{steps}_n{n}", f"runs_*/qlstm_once_final_T{steps}_n{n}"], "QRNN": [f"runs_qrnn/qrnn_new_T{steps}_n{n}"],
             "LSTM": [f"runs_lstm_twins/lstm_T{steps}_f{n}_h{HIDDEN[n]}"]}[model]
    return [json.loads(f.read_text())["val"] for p in names for f in sorted(RES.glob(f"{p}_lr0.01_s*/metrics.json"))]


def box(ax, x, y, w, h, text, color="white", edge=INK, size=9, ink=INK):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec=edge, lw=1.1, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=ink, zorder=4)


def cell():
    fig, ax = plt.subplots(figsize=(10, 4.3))
    def arrow(a, b, **k):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1, shrinkA=0, shrinkB=0, **k), zorder=2)
    box(ax, 0.8, 1.6, 1.5, 0.9, "$x_t$, $h_{t-1}$\narctan", "#dbe9f6")
    ys = [3.4, 2.2, 1.0, -0.2]
    names = ["forget", "input", "candidate", "output"]
    eqs = [r"$f_t=\sigma(k_f z+b_f)$", r"$i_t=\sigma(k_i z+b_i)$", r"$g_t=\tanh(z)$", r"$o_t=\sigma(k_o z+b_o)$"]
    for y, name, eq in zip(ys, names, eqs):
        arrow((1.6, 1.6), (2.45, y))
        box(ax, 3.3, y, 1.65, 0.75, f"circuit\n{name}", "#d5efe5")
        arrow((4.17, y), (4.75, y))
        box(ax, 5.75, y, 1.95, 0.7, eq)
    box(ax, 8.7, 2.6, 2.5, 0.95, "cell state (classical)\n" + r"$c_t=f_t\odot c_{t-1}+i_t\odot g_t$", "#fde3cf")
    box(ax, 8.7, 0.4, 2.5, 0.95, "memory\n" + r"$h_t=o_t\odot\tanh(c_t)$", "#fde3cf")
    arrow((6.77, 3.4), (7.4, 2.9)); arrow((6.77, 2.2), (7.4, 2.55)); arrow((6.77, 1.0), (7.4, 2.25)); arrow((6.77, -0.2), (7.4, 0.2))
    arrow((8.7, 2.08), (8.7, 0.92))
    arrow((8.7, 3.75), (8.7, 3.13)); ax.text(8.7, 3.8, r"$c_{t-1}$", ha="center", va="bottom")
    arrow((9.99, 2.6), (10.7, 2.6)); ax.text(10.75, 2.6, r"$c_t$", va="center")
    arrow((9.99, 0.4), (10.7, 0.4)); ax.text(10.75, 0.4, r"$h_t$ (next step, and after the" + "\nlast step: linear layer, 6 classes)", va="center", fontsize=9)
    ax.set(xlim=(-0.1, 13.3), ylim=(-0.8, 4.3))
    ax.axis("off")
    fig.savefig(OUT / "cell.pdf", bbox_inches="tight")


def steps():
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
    for ax, n in zip(axes, (4, 6, 8)):
        for name, color, mark in (("QLSTM", BLUE, "o"), ("LSTM", GREEN, "^"), ("QRNN", ORANGE, "s")):
            a = [[100 * r["accuracy"] for r in runs(name, n, t)] for t in (16, 32, 64)]
            shift = {"QLSTM": 0, "LSTM": 0.06, "QRNN": 0}[name]
            ax.errorbar(np.arange(3) + shift, [np.mean(v) for v in a], [np.std(v) for v in a], color=color, marker=mark, ms=7, lw=2, capsize=3, label=name)
        ax.set(title=f"{n} qubits / {n} features", xticks=range(3), xticklabels=[16, 32, 64], xlabel="time steps T", ylim=(64, 98))
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("validation accuracy (%)")
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_steps.pdf")


def ablation():
    rows = [("read qubit 0 only (5 seeds)", 18.0, (12.5, 23.5)), ("fixed gate range (5 seeds)", 7.6, (0.5, 14.7)), ("one layer", 5.0, (2.6, 7.5)), ("no arctan", 4.0, (1.5, 6.5)),
            ("RY before RZ", 3.3, (1.4, 5.2)), ("RY for the memory", 1.0, (-1.3, 3.3)), ("small start angles", 0.1, (-2.0, 2.2)), ("no re-uploading", -0.7, (-3.2, 1.9))]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for y, (name, d, ci) in enumerate(rows[::-1]):
        clear = ci is None or ci[0] > 0
        ax.barh(y, d, height=0.58, color=BLUE if clear else "#b9c4d0", zorder=2)
        if ci:
            ax.plot(ci, [y, y], color=INK, lw=1.4, zorder=3)
        ax.text(max(d, ci[1] if ci else d) + 0.3, y, f"{d:+.1f}", va="center", fontsize=9)
    ax.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows[::-1]], xlabel="accuracy lost when this choice is changed (points)", xlim=(-4, 26))
    ax.axvline(0, color=INK, lw=0.8)
    ax.grid(axis="x", alpha=0.25, zorder=0)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(OUT / "ablation.pdf")


def confusion():
    draw_confusion({name: sum(np.array(r["confusion"]) for r in runs(name, 6, 16)) for name in ("QLSTM", "LSTM", "QRNN")}, "confusion")


def confusion_test():
    saved = json.loads((RES / "final_test/confusion.json").read_text())
    draw_confusion({name: np.array(saved[f"{name.lower()}_T16_n6"]) for name in ("QLSTM", "LSTM", "QRNN")}, "confusion_test")


def final():
    """Final test: accuracy against the number of steps, and accuracy of every test person."""
    import csv
    rows = list(csv.DictReader(open(RES / "final_test/summary.csv")))
    people = list(csv.DictReader(open(RES / "final_test/people.csv")))
    names = [k for k in people[0] if k.isdigit()]
    styles = (("QLSTM", BLUE, "o", -0.05), ("LSTM", GREEN, "^", 0.05), ("QRNN", ORANGE, "s", 0))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
    for ax, n in zip(axes, "468"):
        for name, color, mark, shift in styles:
            v = [next(r for r in rows if (r["model"], r["n"], r["steps"]) == (name.lower(), n, t)) for t in ("16", "32", "64")]
            ax.errorbar(np.arange(3) + shift, [float(r["accuracy"]) for r in v], [float(r["sd"]) for r in v], color=color, marker=mark, ms=7, lw=2, capsize=3, label=name)
        ax.set(title=f"{n} qubits / {n} features", xticks=range(3), xticklabels=[16, 32, 64], xlabel="time steps T", ylim=(60, 94))
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("test accuracy (%)")
    axes[1].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 0.36))
    fig.tight_layout()
    fig.savefig(OUT / "final_steps.pdf")

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
    for ax, n in zip(axes, "468"):
        for name, color, mark, shift in styles:
            r = next(r for r in people if (r["model"], r["n"], r["steps"]) == (name.lower(), n, "16"))
            ax.plot(np.arange(9) + 2 * shift, [float(r[k]) for k in names], mark, color=color, ms=6.5, label=name)
        ax.set(title=f"{n} qubits / {n} features", xticks=range(9), xticklabels=names, xlabel="test person", ylim=(45, 102))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("test accuracy (%)")
    axes[0].legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "final_people.pdf")


def draw_confusion(counts, file):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1), sharey=True)
    for ax, (name, c) in zip(axes, counts.items()):
        p = 100 * c / c.sum(1, keepdims=True)
        ax.imshow(p, cmap="Blues", vmin=0, vmax=100)
        for i in range(6):
            for j in range(6):
                if p[i, j] >= 0.5:
                    ax.text(j, i, f"{p[i, j]:.0f}", ha="center", va="center", fontsize=9, color="white" if p[i, j] > 55 else INK)
        ax.set(title=name, xticks=range(6), yticks=range(6), yticklabels=CLASSES, xlabel="predicted")
        ax.set_xticklabels(CLASSES, rotation=40, ha="right")
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("true activity")
    fig.tight_layout()
    fig.savefig(OUT / f"{file}.pdf")


def data():
    """One window of three activities at each stage of the preparation, and what PCA keeps (training people only)."""
    from src.data import har
    X, y, people = har._load_split(ROOT.parent / "UCI HAR Dataset", "train")
    train = ~np.isin(people, (1, 3, 15, 25, 27))
    X, y = X[train].astype(np.float32), y[train]
    pre = har.HARPreprocessor(16, 4, True).fit(X)
    colors, shown = (BLUE, ORANGE, GREEN, "#7a4fa3"), (0, 1, 3)
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 6.6), sharey="row")
    for col, c in enumerate(shown):
        w = X[np.flatnonzero(y == c)[40]]
        z = (w - pre.mu) / pre.sd
        a = har.downsample(z[None], 16)[0]
        f = pre.transform(w[None])[0]
        sec, mid = (np.arange(128) + 0.5) / 50, (np.arange(16) + 0.5) * 8 / 50
        for k, name in enumerate("xyz"):
            axes[0, col].plot(sec, w[:, 6 + k], color=colors[k], lw=1.4, label=f"axis {name}")
            axes[1, col].step(mid, a[:, 6 + k], where="mid", color=colors[k], lw=1.6, label=f"axis {name}")
        for k in range(4):
            axes[2, col].plot(mid, f[:, k], color=colors[k], lw=1.6, marker="osD^"[k], ms=4, label=f"feature {k + 1}")
        axes[0, col].set_title(CLASSES[c])
        axes[2, col].set_xlabel("time (s)")
    for ax, label in zip(axes[:, 0], ("total acceleration (g)", "normalised, averaged\n(T = 16)", "after PCA and\nnormalisation (n = 4)")):
        ax.set_ylabel(label)
    for row in (0, 2):
        axes[row, 2].legend(frameon=False, fontsize=8, ncol=1, loc="center left", bbox_to_anchor=(1, 0.5))
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "data_stages.pdf")

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1, 1.35]})
    for steps, color, mark in ((16, BLUE, "o"), (32, "#4292c6", "s"), (64, "#9ecae1", "D")):
        from sklearn.decomposition import PCA
        d = har.downsample((X - pre.mu) / pre.sd, steps).reshape(-1, 9)
        left.plot(range(1, 10), 100 * np.cumsum(PCA(9).fit(d).explained_variance_ratio_), color=color, marker=mark, ms=5, lw=1.8, label=f"T = {steps}")
    for n in (4, 6, 8):
        left.axvline(n, color=GREY, lw=0.8, ls=":")
    left.set(xlabel="number of PCA features", ylabel="variance kept (%)", xticks=range(1, 10), ylim=(20, 102))
    left.legend(frameon=False)
    left.grid(alpha=0.25)
    m = pre.pca.components_
    im = right.imshow(m, cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
    for i in range(4):
        for j in range(9):
            if abs(m[i, j]) >= 0.15:
                right.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(m[i, j]) > 0.55 else INK)
    right.set(yticks=range(4), yticklabels=[f"feature {k + 1}" for k in range(4)], xticks=range(9))
    right.set_xticklabels([f"{g} {a}" for g in ("body acc.", "ang. vel.", "total acc.") for a in "xyz"], rotation=40, ha="right", fontsize=8)
    right.tick_params(length=0)
    right.spines[:].set_visible(False)
    fig.colorbar(im, ax=right, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(OUT / "pca.pdf")


def table(name):
    import csv
    return list(csv.DictReader(open(RES / f"analysis/{name}.csv")))


def signals():
    """One training window of each activity: the 41st window of the activity in the file order."""
    from src.data import har
    X, y, people = har._load_split(ROOT.parent / "UCI HAR Dataset", "train")
    train = ~np.isin(people, (1, 3, 15, 25, 27))
    X, y = X[train], y[train]
    fig, axes = plt.subplots(2, 6, figsize=(11, 3.7), sharex=True, sharey="row")
    for c in range(6):
        w = X[np.flatnonzero(y == c)[40]]
        for k, color in enumerate((BLUE, ORANGE, GREEN)):
            for row, first in ((0, 6), (1, 3)):
                axes[row, c].plot((np.arange(128) + 0.5) / 50, w[:, first + k], color=color, lw=1.1, label="xyz"[k])
        axes[0, c].set_title(CLASSES[c], fontsize=10)
        axes[1, c].set_xlabel("time (s)")
    axes[0, 0].set_ylabel("total acc. (g)")
    axes[1, 0].set_ylabel("ang. vel. (rad/s)")
    axes[0, 5].legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5), title="axis")
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "signals.pdf")


def forest():
    """QLSTM minus LSTM and minus QRNN with 95% Welch intervals."""
    from scipy import stats
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7), sharey=True)
    labels = [f"n = {n}, T = {t}" for n in (4, 6, 8) for t in (16, 32, 64)]
    for ax, other, color in zip(axes, ("LSTM", "QRNN"), (GREEN, ORANGE)):
        for i, (n, t) in enumerate((n, t) for n in (4, 6, 8) for t in (16, 32, 64)):
            a, b = ([100 * r["accuracy"] for r in runs(m, n, t)] for m in ("QLSTM", other))
            ci = stats.ttest_ind(a, b, equal_var=False).confidence_interval()
            clear = ci.low > 0 or ci.high < 0
            ax.plot([ci.low, ci.high], [8 - i] * 2, color=color, lw=1.8)
            ax.plot(np.mean(a) - np.mean(b), 8 - i, "o", ms=7, mfc=color if clear else "white", mec=color, mew=1.6)
        ax.axvline(0, color=INK, lw=0.9)
        ax.set(title=f"QLSTM minus {other}", xlabel="difference in accuracy (points)", yticks=range(9), yticklabels=labels[::-1])
        ax.grid(axis="x", alpha=0.25)
        ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(OUT / "differences.pdf")


def weights():
    """Accuracy against the number of trainable weights, T = 16."""
    points = {}
    for f in RES.glob("runs*/*_T16_*lr0.01_s*/metrics.json"):
        name = f.parent.name.rsplit("_s", 1)[0]
        kind = next((k for k, start in (("QLSTM", ("qlstm_new_random", "qlstm_once_final_T16")), ("QRNN", ("qrnn_new_T16",)), ("LSTM", ("lstm_T16",)), ("classical block", ("swap_T16",)),
                                        ("RNN", ("rnn_T16",))) if name.startswith(start)), None)
        r = json.loads(f.read_text())
        if kind and "val" in r:
            points.setdefault((kind, r["n_params"], name), []).append(100 * r["val"]["accuracy"])
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    style = {"QLSTM": (BLUE, "o"), "LSTM": (GREEN, "^"), "QRNN": (ORANGE, "s"), "classical block": ("#7a4fa3", "D"), "RNN": (GREY, "v")}
    for kind, (color, mark) in style.items():
        v = sorted((w, np.mean(a), np.std(a)) for (k, w, _), a in points.items() if k == kind)
        ax.errorbar([a[0] for a in v], [a[1] for a in v], [a[2] for a in v], color=color, marker=mark, ms=7, lw=1.3 if kind != "LSTM" else 1.3, capsize=2, label=kind)
    ax.set(xscale="log", xlabel="number of trainable weights (log scale)", ylabel="validation accuracy (%)", xticks=[50, 100, 200, 400, 600], xticklabels=[50, 100, 200, 400, 600])
    ax.minorticks_off()
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "weights.pdf")


def barren():
    rows = table("barren_plateaus")
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey=True)
    for i, start in enumerate(dict.fromkeys(r["start"] for r in rows)):
        for ax, read in zip(axes[i], ("first", "middle", "last")):
            for layers, color, mark in (("1", "#9ecae1", "o"), ("2", "#4292c6", "s"), ("4", BLUE, "D"), ("8", "#08214a", "^")):
                v = [r for r in rows if (r["start"], r["readout"], r["layers"]) == (start, read, layers)]
                ax.semilogy([int(r["qubits"]) for r in v], [float(r["var_first"]) for r in v], color=color, marker=mark, ms=6, lw=1.7, label=f"{layers} layer" + "s" * (layers != "1"))
            ax.set_title(f"{read} qubit, {'uniform start' if start == 'uniform' else 'our start'}", fontsize=10)
            ax.grid(alpha=0.25)
        axes[i, 0].set_ylabel("variance of the gradient")
    for ax in axes[1]:
        ax.set(xlabel="number of qubits", xticks=(2, 4, 6, 8, 10))
    axes[0, 0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "barren_plateaus.pdf")


def memory():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
    grads, curves = table("loss_gradients"), table("loss_gradients_time")
    for name, color in (("QLSTM", BLUE), ("QRNN", ORANGE)):
        for steps, style, mark in (("16", "-", "o"), ("32", "--", "s"), ("64", ":", "D")):
            v = [r for r in grads if r["model"] == name and r["steps"] == steps]
            axes[0].semilogy([int(r["qubits"]) for r in v], [float(r["var_all"]) for r in v], style, color=color, marker=mark, ms=6, label=f"{name}, T = {steps}")
        for n, style in (("4", "-"), ("6", "--"), ("8", ":")):
            v = [r for r in curves if (r["model"], r["steps"], r["qubits"], r["state"]) == (name, "64", n, "random start")]
            axes[1].semilogy([int(r["step"]) for r in v], [float(r["relative_size"]) for r in v], style, color=color, lw=1.6, label=f"{name}, n = {n}")
        v = [r for r in curves if (r["model"], r["steps"], r["qubits"], r["state"]) == (name, "64", "8", "trained")]
        axes[2].semilogy([int(r["step"]) for r in v], [float(r["relative_size"]) for r in v], color=color, lw=2, label=name)
    for name, color in (("lstm", GREEN), ("rnn", GREY)):
        v = [r for r in table("influence_classical") if (r["model"], r["steps"], r["features"]) == (name, "64", "8")]
        axes[2].semilogy([int(r["step"]) for r in v], [float(r["relative_size"]) for r in v], "--", color=color, lw=2, label=name.upper())
    axes[0].set(xlabel="number of qubits", ylabel="variance of the loss gradient", xticks=(2, 4, 6, 8), title="random start")
    for ax, title in zip(axes[1:], ("random start, T = 64", "after training, T = 64, n = 8")):
        ax.set(xlabel="time step", ylabel="relative influence", title=title)
    axes[2].axhline(0.1, color=GREY, lw=0.9)
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "memory.pdf")


def noise():
    rows = table("noise")
    kinds = {k: [r for r in rows if r["noise"] == k or r["noise"] == "none"] for k in dict.fromkeys(r["noise"] for r in rows)}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    columns = (("gate_error", "error of a CNOT (%)", 100), ("reading_error", "readout error (%)", 100), ("shots", "number of shots", 1))
    for ax, (column, label, scale) in zip(axes, columns):
        others = [c for c, _, _ in columns if c != column]
        for name, color in (("QLSTM", BLUE), ("QRNN", ORANGE)):
            for n, style, mark in (("4", ":", "o"), ("6", "--", "s"), ("8", "-", "D")):
                v = {}
                for r in rows:
                    if r["model"] == name and r["qubits"] == n and all(float(r[c]) == 0 for c in others) and (column != "shots" or float(r["shots"]) > 0):
                        v.setdefault(scale * float(r[column]), []).append(float(r["accuracy"]))
                x = sorted(v)
                ax.plot(x, [np.mean(v[k]) for k in x], style, color=color, marker=mark, ms=5.5, lw=1.7, label=f"{name}, n = {n}")
        ax.set_xlabel(label)
        ax.grid(alpha=0.25)
        if column == "shots":
            ax.set_xscale("log", base=2)
            ax.set_xticks(x, [f"{int(k):,}" for k in x])
            ax.minorticks_off()
    axes[0].set_ylabel("validation accuracy (%)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "noise.pdf")


def ibm():
    """Left: measured against exact values (4 qubits, every step alone). Others: error of the memory for complete windows."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from noise_study import measure, observables
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.5))
    D, A = np.load(RES / "ibm/input.npz"), np.load(RES / "ibm/A_ibm_kingston_20.npz")
    angles = np.arctan(np.concatenate([D["x"], np.concatenate([0 * D["h"][:, :1], D["h"][:, :-1]], 1) if D["h"].shape[1] == 16 else D["h"][:, :-1]], -1)).reshape(-1, 8).astype(float)
    exact = np.stack([measure(observables(w.astype(float), 0), angles) for w in D["weights"]], 1)
    got = A["z"].reshape(exact.shape)
    assert np.corrcoef(exact.ravel(), got.ravel())[0, 1] > 0.98
    axes[0].plot([-1, 1], [-1, 1], color=INK, lw=0.9)
    axes[0].plot(exact.ravel(), got.ravel(), ".", ms=2, color=ORANGE, alpha=0.4, rasterized=True)
    axes[0].set(xlabel="exact value", ylabel="measured value", title="n = 4, each step alone", aspect="equal")
    files = {4: ("input", "B_ibm_kingston_20", "B_fake_fez_20_fast", "B_ideal_20_fast"), 6: ("input_n6", "B_ibm_kingston_20_n6_v2", "B_fake_fez_20_fast_n6", "B_ideal_20_fast_n6"),
             8: ("input_n8", "B_ibm_kingston_20_n8", "B_fake_fez_20_fast_n8", "B_ideal_20_fast_n8")}
    for ax, (n, (inp, *names)) in zip(axes[1:], files.items()):
        h = np.load(RES / f"ibm/{inp}.npz")["h"]
        for f, color, mark, label in zip(names, (ORANGE, BLUE, GREY), "os^", ("IBM Kingston", "simulated noise", "shots only")):
            ax.plot(range(1, 17), abs(np.load(RES / f"ibm/{f}.npz")["h"] - h)[:, 1:].mean((0, 2)), color=color, marker=mark, ms=4, lw=1.5, label=label)
        ax.set(title=f"n = {n}, complete windows", xlabel="time step", ylim=(0, 0.09))
    axes[1].set_ylabel("mean error of the memory h")
    axes[3].legend(frameon=False, fontsize=8, loc="upper left")
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "ibm.pdf")


def convergence():
    """Development runs with 6 qubits, 16 steps: one thin line per seed, dot = epoch whose weights are kept."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3), sharey=True)
    folders = {"QLSTM": ("runs_qlstm_sizes/qlstm_new_random_T16_n6", BLUE), "LSTM": ("runs_lstm_twins/lstm_T16_f6_h4", GREEN), "QRNN": ("runs_qrnn/qrnn_new_T16_n6", ORANGE)}
    for name, (folder, color) in folders.items():
        found = sorted(RES.glob(f"{folder}_lr0.01_s*/history.csv"))
        assert len(found) == 5, name
        for k, f in enumerate(found):
            h = np.genfromtxt(f, delimiter=",", names=True)
            best = h["val_loss"].argmin()
            for ax, column in zip(axes, ("train_loss", "val_loss")):
                ax.loglog(h["epoch"], h[column], color=color, lw=1.1, alpha=0.75, label=name if k == 0 else None)
                ax.plot(h["epoch"][best], h[column][best], "o", color=color, ms=5)
    for ax, title in zip(axes, ("training loss", "validation loss")):
        ax.set(xlabel="epoch", title=title, xticks=[1, 3, 10, 30, 100, 300], xticklabels=[1, 3, 10, 30, 100, 300], yticks=[0.1, 0.2, 0.5, 1, 2], yticklabels=[0.1, 0.2, 0.5, 1, 2])
        ax.minorticks_off()
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("cross-entropy")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "convergence.pdf")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (signals, data, cell, steps, forest, weights, ablation, confusion, confusion_test, final, barren, memory, noise, ibm, convergence):
        if len(sys.argv) == 1 or f.__name__ in sys.argv[1:]:
            f()


if __name__ == "__main__":
    main()
