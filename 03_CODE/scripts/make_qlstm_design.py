"""Write the 2 x 2 QLSTM design comparison to configs/qlstm_design/ :  python scripts/make_qlstm_design.py

T=16, 4 qubits, lr 0.01, same data/train settings as the LSTMs. Run with:  python scripts/run_grid.py --dir qlstm_design
    A = chain + k,b    B = ring + k,b    C = chain + W    BC = ring + W
"""
import yaml

from make_grid import OUT, base

DESIGN = OUT.parent / "qlstm_design"
VERSIONS = {"A": ("chain", "learned"), "B": ("ring", "learned"), "C": ("chain", "linear"), "BC": ("ring", "linear")}


def main():
    DESIGN.mkdir(parents=True, exist_ok=True)
    for name, (entangler, gate_range) in VERSIONS.items():
        c = base(f"qlstm_{name}_T16_n4_lr0.01", 16, {
            "type": "qlstm", "hidden_size": 4, "n_qubits": 4, "n_layers": 1, "encoding": "paper", "readout": "all",
            "rot_order": "rz_ry", "memory_axis": "RX", "entangler": entangler, "gate_range": gate_range,
            "init_std": 1.0, "simulator": "formula"})
        c["train"]["lr"], c["output_dir"] = 0.01, "results/runs_qlstm_design"
        (DESIGN / f"{c['experiment']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    print(f"wrote {len(VERSIONS)} configs to {DESIGN}")


if __name__ == "__main__":
    main()
