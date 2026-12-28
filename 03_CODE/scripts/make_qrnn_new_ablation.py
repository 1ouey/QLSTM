"""Ablation of the new QRNN (circuit of the new QLSTM), one change at a time, T=16, 4 qubits. Writes configs/qrnn_new_ablation/ :
    python scripts/make_qrnn_new_ablation.py ; python scripts/run_grid.py --dir qrnn_new_ablation
The full version is results/runs_qrnn/qrnn_new_T16_n4_*. Replaces configs/qrnn_ablation (older circuit, never trained).
"""
import yaml

from make_grid import OUT

ABLATION = OUT.parent / "qrnn_new_ablation"
VERSIONS = {"no_readout_all": {"readout": "qubit0"}, "no_second_layer": {"n_layers": 1}, "no_arctan": {"angle_map": "none"},
            "no_rz_first": {"rot_order": "ry_rz"}, "no_rx_memory": {"memory_axis": "RY"}, "no_large_init": {"init_std": 0.1},
            "no_final_rotation": {"final_rotation": False}, "with_reupload": {"reupload": True}}


def main():
    ABLATION.mkdir(parents=True, exist_ok=True)
    text = (OUT.parent / "qrnn" / "qrnn_new_T16_n4_lr0.01.yaml").read_text()
    for name, change in VERSIONS.items():
        c = yaml.safe_load(text)
        c["model"].update(change)
        c["experiment"], c["output_dir"] = f"qrnn_new_{name}_T16_n4_lr0.01", "results/runs_qrnn_new_ablation"
        (ABLATION / f"{c['experiment']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    print(f"wrote {len(VERSIONS)} configs to {ABLATION}")


if __name__ == "__main__":
    main()
