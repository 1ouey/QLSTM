"""Write the QLSTM design comparisons to configs/qlstm_design/ :  python scripts/make_qlstm_design.py

T=16, 4 qubits, lr 0.01, same data/train settings as the LSTMs. Run with:  python scripts/run_grid.py --dir qlstm_design
    A = chain + k,b    B = ring + k,b    C = chain + W    BC = ring + W
    S = A + trainable angle scaling    T = A + arctan encoding    ST = A + both
    R = A + data re-uploading (2 layers)    RT = T + data re-uploading
    H = handout circuit (no changes), reference row
"""
import yaml

from make_grid import OUT, base

DESIGN = OUT.parent / "qlstm_design"
REUPLOAD = {"n_layers": 2, "reupload": True, "simulator": "statevector"}
VERSIONS = {"A": {}, "B": {"entangler": "ring"}, "C": {"gate_range": "linear"},
            "BC": {"entangler": "ring", "gate_range": "linear"},
            "S": {"angle_scale": "learned"}, "T": {"angle_map": "arctan"},
            "ST": {"angle_map": "arctan", "angle_scale": "learned"},
            "R": REUPLOAD, "RT": {"angle_map": "arctan", **REUPLOAD},
            "H": {"readout": "qubit0", "rot_order": "ry_rz", "memory_axis": "RY", "gate_range": "fixed", "init_std": 0.1}}


def main():
    DESIGN.mkdir(parents=True, exist_ok=True)
    for name, options in VERSIONS.items():
        c = base(f"qlstm_{name}_T16_n4_lr0.01", 16, {
            "type": "qlstm", "hidden_size": 4, "n_qubits": 4, "n_layers": 1, "encoding": "paper", "readout": "all",
            "rot_order": "rz_ry", "memory_axis": "RX", "entangler": "chain", "gate_range": "learned",
            "init_std": 1.0, "simulator": "formula", **options})
        c["train"]["lr"], c["output_dir"] = 0.01, "results/runs_qlstm_design"
        (DESIGN / f"{c['experiment']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    print(f"wrote {len(VERSIONS)} configs to {DESIGN}")


if __name__ == "__main__":
    main()
