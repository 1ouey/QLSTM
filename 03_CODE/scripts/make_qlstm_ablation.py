"""Ablation of the final QLSTM (RT): undo one of the five fixes, or the re-uploading, at a time (T=16, 4 qubits).
Writes configs/qlstm_ablation/ :
    python scripts/make_qlstm_ablation.py
Already trained in configs/qlstm_design: RT without arctan = R, RT with 1 layer = T.
Run with:  python scripts/run_grid.py --dir qlstm_ablation

Also writes configs/qlstm_seeds/ : full RT, the three versions with small effects, no_reupload, T (1 layer) and R (no arctan), for 10 more seeds. They have their own
output folder so that the 5-seed tables do not change.
Run with:  python scripts/run_grid.py --dir qlstm_seeds --seeds 101 102 103 104 105 106 107 108 109 110
"""
import yaml

from make_grid import OUT

ABLATION = OUT.parent / "qlstm_ablation"
UNDO = {"no_readout_all": {"readout": "qubit0"},      # one value copied to every slot
        "no_rz_first": {"rot_order": "ry_rz"},        # last RZ layer has no effect
        "no_rx_memory": {"memory_axis": "RY"},        # x and h turn around the same axis
        "no_learned_gate": {"gate_range": "fixed"},   # plain sigmoid(<Z>)
        "no_large_init": {"init_std": 0.1},           # small starting angles
        "no_reupload": {"reupload": False}}           # still 2 layers, but the data enters only once


def main():
    ABLATION.mkdir(parents=True, exist_ok=True)
    ref = yaml.safe_load((OUT.parent / "qlstm_design" / "qlstm_RT_T16_n4_lr0.01.yaml").read_text())
    for name, change in UNDO.items():
        c = yaml.safe_load(yaml.safe_dump(ref))
        c["model"].update(change)
        c["experiment"], c["output_dir"] = f"qlstm_RT_{name}_T16_n4_lr0.01", "results/runs_qlstm_ablation"
        (ABLATION / f"{c['experiment']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    print(f"wrote {len(UNDO)} configs to {ABLATION}")
    seeds = OUT.parent / "qlstm_seeds"
    seeds.mkdir(parents=True, exist_ok=True)
    for name in ("full", "no_rz_first", "no_rx_memory", "no_large_init", "no_reupload"):
        c = yaml.safe_load(yaml.safe_dump(ref))
        c["model"].update(UNDO.get(name, {}))
        c["experiment"], c["output_dir"] = f"qlstm_RT_{name}_T16_n4_lr0.01", "results/runs_qlstm_seeds"
        (seeds / f"{c['experiment']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    for name in ("T", "R"):                             # 1 layer ; without arctan: same configs as in qlstm_design
        c = yaml.safe_load((OUT.parent / "qlstm_design" / f"qlstm_{name}_T16_n4_lr0.01.yaml").read_text())
        c["output_dir"] = "results/runs_qlstm_seeds"
        (seeds / f"{c['experiment']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    print(f"wrote 7 configs to {seeds}")


if __name__ == "__main__":
    main()
