"""Compare the circuit ideas with the reference:  python scripts/compare_ideas.py [--results DIR]
Rule fixed on 2026-12-26, before any result: keep an idea if it gains at least 2 points on both inner splits with 4 qubits
AND at least 2 points on average with 6 qubits. The winner is then confirmed on the usual split with new seeds.
"""
import argparse
import json
from pathlib import Path

from make_qlstm_ideas import VERSIONS

ROOT = Path(__file__).resolve().parent.parent
SEEDS, MIN_GAIN = (42, 7, 123), 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args()

    def acc(n, name, split):
        """Mean accuracy (%) of the 3 seeds, None if a run is missing."""
        runs = [Path(a.results) / f"runs_qlstm_ideas_n{n}" / f"idea_n{n}_{name}_split{split}_s{s}" / "metrics.json" for s in SEEDS]
        if not all(r.exists() for r in runs):
            return None
        return 100 * sum(json.loads(r.read_text())["val"]["accuracy"] for r in runs) / len(runs)

    passed = {4: set(), 6: set()}
    for n in (4, 6):
        ref = [acc(n, "reference", k) for k in (0, 1)]
        print(f"\n{n} qubits, reference: " + " / ".join("missing" if r is None else f"{r:.1f}" for r in ref))
        for name in VERSIONS:
            if name == "reference":
                continue
            got = [acc(n, name, k) for k in (0, 1)]
            if None in got + ref:
                print(f"  {name:28} incomplete")
                continue
            gain = [g - r for g, r in zip(got, ref)]
            ok = min(gain) >= MIN_GAIN if n == 4 else sum(gain) / 2 >= MIN_GAIN
            print(f"  {name:28} {got[0]:.1f} / {got[1]:.1f}   gain {gain[0]:+.1f} / {gain[1]:+.1f}  {'PASS' if ok else ''}")
            if ok:
                passed[n].add(name)
    print("\npass at both sizes:", ", ".join(sorted(passed[4] & passed[6])) or "none")


if __name__ == "__main__":
    main()
