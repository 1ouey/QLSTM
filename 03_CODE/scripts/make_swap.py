"""Classical-swap control of the QLSTM (RT) at every size: configs/swap/ :  python scripts/make_swap.py
Same configs as the QLSTM with `simulator: classical` (src/quantum/swap.py). Fixed before the results: a mean difference below 2 points
counts as "no useful difference" if the 95% interval also stays within 2 points; otherwise the comparison is undecided or one side wins.
"""
import yaml

from make_grid import OUT


def main():
    out = OUT.parent / "swap"
    out.mkdir(parents=True, exist_ok=True)
    for n in (4, 6, 8):
        for t in (16, 32, 64):
            folder = "qlstm_design" if (n, t) == (4, 16) else "qlstm_final"
            c = yaml.safe_load((OUT.parent / folder / f"qlstm_RT_T{t}_n{n}_lr0.01.yaml").read_text())
            c["model"]["simulator"] = "classical"
            c["experiment"], c["output_dir"] = f"swap_T{t}_n{n}_lr0.01", "results/runs_swap"
            (out / f"{c['experiment']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    print("wrote 9 configs to", out)


if __name__ == "__main__":
    main()
