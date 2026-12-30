"""Second classical control: a block as wide as the frozen circuit (src/quantum/swap.py, FairBlock):  python scripts/make_swap_fair.py
Same configs as the frozen QLSTM at T=16 with `simulator: classical_fair` -> configs/swap_fair/, results in results/runs_swap_fair/.

Fixed before the results: 5 usual seeds, nothing tuned. QLSTM minus block, paired on the seeds, on the 5 validation people:
"circuit better" or "block better" if the 95% interval excludes 0; "no useful difference" if it stays within 2 points; else undecided.
With n=4 the frozen QLSTM has the seeds 101 to 110 only, so this size uses Welch's interval (also fixed before the results).
Decided after the final test of the other models; not evaluated on the test people without a new decision.
"""
import yaml

from loss_gradients import ROOT, config


def main():
    out = ROOT / "configs/swap_fair"
    out.mkdir(parents=True, exist_ok=True)
    for n in (4, 6, 8):
        c = config("QLSTM", n, 16)
        c["model"]["simulator"] = "classical_fair"
        c["experiment"], c["output_dir"] = f"swap_fair_T16_n{n}_lr0.01", "results/runs_swap_fair"
        (out / f"{c['experiment']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
        print("wrote", c["experiment"])


if __name__ == "__main__":
    main()
