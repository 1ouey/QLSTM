"""Write the QRNN configs to configs/qrnn/ :  python scripts/make_qrnn.py

handout  = Project 11 listing 5 (1 layer) ; improved = one circuit of the final QLSTM (RT), no gates. T=16, 4 and 8 qubits
(new = circuit of the frozen QLSTM: also 6 qubits, and T=32, 64), same data/train settings as the LSTM and QLSTM. Run with:  python scripts/run_grid.py --dir qrnn
"""
import yaml

from make_grid import OUT, base

QRNN = OUT.parent / "qrnn"
VERSIONS = {"handout": {"n_layers": 1, "rot_order": "rx_ry", "memory_axis": "RY", "reupload": False, "angle_map": "none",
                        "init": "uniform"},
            "improved": {"n_layers": 2, "rot_order": "rz_ry", "memory_axis": "RX", "reupload": True, "angle_map": "arctan",
                         "init": "normal", "init_std": 1.0}}
# only the changes that helped the QLSTM (2026-12-27): no re-uploading, plus the final rotation
VERSIONS["new"] = {**VERSIONS["improved"], "reupload": False, "final_rotation": True}


def main():
    QRNN.mkdir(parents=True, exist_ok=True)
    for name, options in VERSIONS.items():
        for n, steps in [(4, 16), (8, 16)] + ([(6, 16), (4, 32), (6, 32), (8, 32), (4, 64), (6, 64), (8, 64)] if name == "new" else []):
            c = base(f"qrnn_{name}_T{steps}_n{n}_lr0.01", steps, {
                "type": "qrnn", "hidden_size": n, "n_qubits": n, "readout": "all", "entangler": "chain",
                "simulator": "statevector", **options})
            c["data"]["n_features"], c["train"]["lr"], c["output_dir"] = n, 0.01, "results/runs_qrnn"
            (QRNN / f"{c['experiment']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    print(f"wrote {len(list(QRNN.glob('*.yaml')))} configs to {QRNN}")


if __name__ == "__main__":
    main()
