"""python ibm/compare_sizes.py   -> results/ibm/ibm_sizes.csv and .png : whole recordings (part B) on IBM Kingston with 4, 6 and 8 qubits.

Error of a circuit: measured <Z> against the exact <Z> for the same inputs, that is with the memory that really went into that circuit.
r = CNOT error rate of the noise study (depolarising) that shrinks the values as much as the computer did.
Expected: the same 20 recordings simulated 200 times with that r and 1,024 shots.
"""
import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from noise_study import measure, observables, sigmoid  # noqa: E402

OUT = ROOT / "results/ibm"
NAMES = ["walking", "upstairs", "downstairs", "sitting", "standing", "laying"]
FILES = {4: ("input", "B_ibm_kingston_20", "B_fake_fez_20_fast", "B_ideal_20_fast"),
         6: ("input_n6", "B_ibm_kingston_20_n6_v2", "B_fake_fez_20_fast_n6", "B_ideal_20_fast_n6"),
         8: ("input_n8", "B_ibm_kingston_20_n8", "B_fake_fez_20_fast_n8", "B_ideal_20_fast_n8")}


def slope(a, b):
    return np.polyfit(a.ravel(), b.ravel(), 1)[0]


def simulate(D, r, times, rng):
    """Scores (times, 20, 6) of the whole model with gate error r and 1,024 shots."""
    x, n = D["x"].astype(float), D["x"].shape[2]
    circuits, out = [observables(w.astype(float), r) for w in D["weights"]], []
    x = np.tile(x, (times, 1, 1))
    h = c = np.zeros((len(x), n))
    for t in range(x.shape[1]):
        z = np.stack([measure(o, np.arctan(np.concatenate([x[:, t], h], 1))) for o in circuits], 1)
        z = 2 * rng.binomial(1024, np.clip((1 + z) / 2, 0, 1)) / 1024 - 1
        i, f, o = (sigmoid(D["scale"][k] * z[:, k] + D["bias"][k]) for k in range(3))
        c = f * c + i * np.tanh(z[:, 3])
        h = o * np.tanh(c)
    out = h @ D["head_w"].T + D["head_b"]
    return out.reshape(times, -1, 6)


rows = []
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9))
for n, (inp, real, noisy, ideal) in FILES.items():
    D, R = np.load(OUT / f"{inp}.npz"), np.load(OUT / f"{real}.npz")
    y, sim, h = D["y"], D["logits"].argmax(1), R["h"]
    angles = np.arctan(np.concatenate([D["x"], h[:, :-1]], -1)).reshape(-1, 2 * n).astype(float)
    exact = np.stack([measure(observables(w.astype(float), 0), angles) for w in D["weights"]], 1)
    got, raw = R["z"].reshape(exact.shape), R["raw"].reshape(exact.shape)
    grid = np.arange(0, 0.0305, 0.001)
    shrink = [slope(exact, np.stack([measure(observables(w.astype(float), r), angles) for w in D["weights"]], 1)) for r in grid]
    r = float(np.interp(-slope(exact, got), -np.array(shrink), grid))
    scores = h[:, -1] @ D["head_w"].T + D["head_b"]
    answer, s = scores.argmax(1), np.sort(D["logits"], 1)
    margin = s[:, -1] - s[:, -2]
    many = simulate(D, r, 200, np.random.default_rng(0)).argmax(2) == sim
    same = many.sum(1)
    rows.append([n, 4 * n, 2 * (n - 1), (answer == sim).sum(), (answer == y).sum(), (sim == y).sum(), abs(raw - exact).mean(), abs(got - exact).mean(),
                 slope(exact, got), r, abs(h - D["h"])[:, -4:].mean(), abs(scores - D["logits"]).mean(), same.mean(), *np.percentile(same, [2.5, 97.5])])
    print(n, "qubits:", [round(float(v), 4) for v in rows[-1][3:]])
    print("   error of <Z> by position in the line:", abs(got - exact).mean((0, 1)).round(3))
    for k in np.flatnonzero(answer != sim):
        print(f"   recording {k + 1} ({NAMES[y[k]]}): simulator {NAMES[sim[k]]}, IBM {NAMES[answer[k]]}, margin {margin[k]:.2f} (rank "
              f"{(margin < margin[k]).sum() + 1} of 20), kept in {100 * many[:, k].mean():.0f}% of the simulations")
    print("   smallest margins:", np.sort(margin)[:5].round(2))
    for ax, file, title in zip(axes, (real, noisy, ideal), ("IBM Kingston", "simulated noise (Fez)", "random shots only")):
        e = abs(np.load(OUT / f"{file}.npz")["h"] - D["h"])[:, 1:].mean((0, 2))
        ax.plot(range(1, 17), e, marker="osD"[(n - 4) // 2], ms=4, color=("#9ecae1", "#4292c6", "#08306b")[(n - 4) // 2], label=f"{n} qubits")
        ax.set(title=title, xlabel="time step", ylim=(0, 0.1), ylabel="mean error of the memory h")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
with open(OUT / "ibm_sizes.csv", "w", newline="") as f:
    csv.writer(f).writerows([["qubits", "qubits_used", "cnots", "same_as_simulator", "right", "right_simulator", "z_error_raw", "z_error", "slope", "r",
                              "memory_error_last4", "score_error", "expected_same", "expected_low", "expected_high"], *rows])
fig.tight_layout()
fig.savefig(OUT / "ibm_sizes.png", dpi=160)
