"""Screening of circuit ideas on top of the final QLSTM (RT), T=16, 4 and 6 qubits. Writes configs/qlstm_ideas/ :
    python scripts/make_qlstm_ideas.py
idea_n4_* and idea_n6_* : 7 versions x 2 inner splits (train 11 people, select 5, disjoint); only the 16 training people
are used, the validation people stay out. 42 runs per size:
    python scripts/run_grid.py --dir qlstm_ideas --pattern 'idea_n4_*' --seeds 42 7 123
    python scripts/compare_ideas.py
Also: two_features_T16_n4 (8 features on 4 qubits; separate experiment, 6 and 8 qubits would need 12 and 16 features)
and chen_T16_f4_h4 (circuit of the original QLSTM paper, 8 qubits); usual split, 5 seeds.
"""
import yaml

from make_grid import OUT

IDEAS = OUT.parent / "qlstm_ideas"
SLOT, FINAL = {"gate_range": "slot"}, {"final_rotation": True}
ZX = {"readout": "zx", "extra_angle": "memory"}                                   # hidden = 2n
VERSIONS = {"reference": {}, "read_zx": ZX, "slot_scale": SLOT, "final_rotation": FINAL,
            "slot_scale_final_rotation": {**SLOT, **FINAL}, "read_zx_slot_scale": {**ZX, **SLOT},
            "square": {"extra_angle": "square"}}


def main():
    IDEAS.mkdir(parents=True, exist_ok=True)
    text = (OUT.parent / "qlstm_design" / "qlstm_RT_T16_n4_lr0.01.yaml").read_text()

    def write(name, folder, model, data):
        c = yaml.safe_load(text)
        c["model"].update(model)
        c["data"].update(data)
        c["experiment"], c["output_dir"] = name, f"results/{folder}"
        (IDEAS / f"{name}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
        return c

    for n in (4, 6):
        for name, change in VERSIONS.items():
            for split in (0, 1):
                hidden = 2 * n if change.get("readout") == "zx" else n
                write(f"idea_n{n}_{name}_split{split}", f"runs_qlstm_ideas_n{n}",
                      {**change, "n_qubits": n, "hidden_size": hidden}, {"n_features": n, "inner_split": split})
    write("two_features_T16_n4_lr0.01", "runs_qlstm_two_features", {"extra_angle": "features"}, {"n_features": 8})
    c = yaml.safe_load(text)
    c["model"] = {"type": "qlstm_chen", "hidden_size": 4, "n_layers": 2, "init_std": 1.0}
    c["experiment"], c["output_dir"] = "chen_T16_f4_h4_lr0.01", "results/runs_qlstm_chen"
    (IDEAS / "chen_T16_f4_h4_lr0.01.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    print(f"wrote {4 * len(VERSIONS) + 2} configs to {IDEAS}")


if __name__ == "__main__":
    main()
