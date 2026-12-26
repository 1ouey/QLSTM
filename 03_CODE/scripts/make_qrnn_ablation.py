"""QRNN ablation: the improved QRNN minus one change at a time, T=16, 4 qubits. Writes configs/qrnn_ablation/ :
    python scripts/make_qrnn_ablation.py ; python scripts/run_grid.py --dir qrnn_ablation
`full` is the improved QRNN again, so that the whole comparison comes from one computer.
"""
import yaml

from make_grid import OUT

ABLATION = OUT.parent / "qrnn_ablation"
VERSIONS = {"full": {}, "no_readout_all": {"readout": "qubit0"}, "no_rz_first": {"rot_order": "ry_rz"},
            "no_rx_memory": {"memory_axis": "RY"}, "no_large_init": {"init_std": 0.1}, "no_reupload": {"reupload": False},
            "no_arctan": {"angle_map": "none"}}


def main():
    ABLATION.mkdir(parents=True, exist_ok=True)
    text = (OUT.parent / "qrnn" / "qrnn_improved_T16_n4_lr0.01.yaml").read_text()
    for name, change in VERSIONS.items():
        c = yaml.safe_load(text)
        c["model"].update(change)
        c["experiment"], c["output_dir"] = f"qrnn_{name}_T16_n4_lr0.01", "results/runs_qrnn_ablation"
        (ABLATION / f"{c['experiment']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    print(f"wrote {len(VERSIONS)} configs to {ABLATION}")


if __name__ == "__main__":
    main()
