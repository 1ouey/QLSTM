"""Write the configs of the final QLSTM (RT) at other sequence lengths to configs/qlstm_final/ :
    python scripts/make_qlstm_final.py
The T=16, 4-qubit run is configs/qlstm_design/qlstm_RT_T16_n4_lr0.01. Run with:  python scripts/run_grid.py --dir qlstm_final
"""
import yaml

from make_grid import OUT

FINAL = OUT.parent / "qlstm_final"


def main():
    FINAL.mkdir(parents=True, exist_ok=True)
    ref = yaml.safe_load((OUT.parent / "qlstm_design" / "qlstm_RT_T16_n4_lr0.01.yaml").read_text())
    for t in (32, 64):
        c = yaml.safe_load(yaml.safe_dump(ref))
        c["experiment"], c["data"]["n_steps"], c["output_dir"] = f"qlstm_RT_T{t}_n4_lr0.01", t, "results/runs_qlstm_final"
        (FINAL / f"{c['experiment']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    print(f"wrote 2 configs to {FINAL}")


if __name__ == "__main__":
    main()
