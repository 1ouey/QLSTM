"""Screening of circuit ideas on top of the final QLSTM (RT), T=16, 4 qubits. Writes configs/qlstm_ideas/ :
    python scripts/make_qlstm_ideas.py
Only the 16 training people are used: two inner splits (train 11, select 5, disjoint), the validation people stay out.
Run with:  python scripts/run_grid.py --dir qlstm_ideas --pattern 'idea_*' --seeds 42 7 123
Also writes chen_T16_f4_h4 (circuit of the original QLSTM paper, 8 qubits, usual split), 5 seeds.
"""
import yaml

from make_grid import OUT

IDEAS = OUT.parent / "qlstm_ideas"
SLOT, FINAL = {"gate_range": "slot"}, {"final_rotation": True}
ZX = {"readout": "zx", "extra_angle": "memory", "hidden_size": 8}
VERSIONS = {"reference": {}, "two_features": {"extra_angle": "features"}, "read_zx": ZX, "slot_scale": SLOT,
            "final_rotation": FINAL, "slot_scale_final_rotation": {**SLOT, **FINAL}, "read_zx_slot_scale": {**ZX, **SLOT},
            "square": {"extra_angle": "square"}}


def main():
    IDEAS.mkdir(parents=True, exist_ok=True)
    text = (OUT.parent / "qlstm_design" / "qlstm_RT_T16_n4_lr0.01.yaml").read_text()
    for name, change in VERSIONS.items():
        for split in (0, 1):
            c = yaml.safe_load(text)
            c["model"].update(change)
            c["data"]["inner_split"] = split
            if name == "two_features":
                c["data"]["n_features"] = 8
            c["experiment"], c["output_dir"] = f"idea_{name}_split{split}", "results/runs_qlstm_ideas"
            (IDEAS / f"{c['experiment']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    c = yaml.safe_load(text)
    c["model"] = {"type": "qlstm_chen", "hidden_size": 4, "n_layers": 2, "init_std": 1.0}
    c["experiment"], c["output_dir"] = "chen_T16_f4_h4_lr0.01", "results/runs_qlstm_chen"
    (IDEAS / "chen_T16_f4_h4_lr0.01.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    print(f"wrote {2 * len(VERSIONS) + 1} configs to {IDEAS}")


if __name__ == "__main__":
    main()
