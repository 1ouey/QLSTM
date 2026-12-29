"""python ibm/plot_ibm.py   -> results/ibm/ibm_run.png and the numbers of the report: real computer, simulated noise, only random shots."""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results/ibm"
D = np.load(OUT / "input.npz")
RUNS = {"IBM Kingston": ("ibm_kingston_20", "#d95f0e", "o"), "simulated noise (Fez)": ("fake_fez_20_fast", "#08519c", "s"),
        "random shots only": ("ideal_20_fast", "#7f7f7f", "^")}
exact, y, sim = D["z"], D["y"], D["logits"].argmax(1)


def logits(h):
    return h[:, -1] @ D["head_w"].T + D["head_b"]


def margin(v):
    s = np.sort(v, 1)
    return s[:, -1] - s[:, -2]


fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9))
for name, (file, colour, mark) in RUNS.items():
    a, b = np.load(OUT / f"A_{file}.npz"), np.load(OUT / f"B_{file}.npz")
    slope, shift = np.polyfit(exact.ravel(), a["z"].ravel(), 1)
    print(f"{name}: <Z> error raw {abs(a['raw'] - exact).mean():.4f} corrected {abs(a['z'] - exact).mean():.4f}, slope {slope:.3f} shift {shift:+.3f}")
    for part, r in (("A", a), ("B", b)):
        e = abs(r["h"] - D["h"])[:, 1:]
        v = logits(r["h"])
        print(f"   {part}: memory error mean {e.mean():.4f}, steps 1-4 {e[:, :4].mean():.4f}, 13-16 {e[:, -4:].mean():.4f} | same class "
              f"{(v.argmax(1) == sim).sum()}, right {(v.argmax(1) == y).sum()} of {len(y)} | logit error {abs(v - D['logits']).mean():.3f}")
        axes[1 if part == "A" else 2].plot(range(1, 17), e.mean((0, 2)), marker=mark, ms=4, color=colour, label=name)
    if name.startswith("IBM"):
        axes[0].plot([-1, 1], [-1, 1], color="black", lw=0.8)
        axes[0].plot(exact.ravel(), a["z"].ravel(), ".", ms=2, alpha=0.25, color=colour)
print("margin between the two best classes, exact:", margin(D["logits"]).round(2))
axes[0].set(xlabel="exact value of <Z>", ylabel="IBM Kingston, reading errors corrected", title="5,120 measured values (part A)")
for ax, title in zip(axes[1:], ("A: every step alone", "B: whole recording on the computer")):
    ax.set(xlabel="time step", ylabel="mean error of the memory h", title=title, ylim=(0, 0.1))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "ibm_run.png", dpi=160)
