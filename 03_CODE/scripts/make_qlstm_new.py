"""New QLSTM (2026-12-27): only the changes that helped, i.e. RT without data re-uploading, plus the final rotation.
    python scripts/make_qlstm_new.py  -> configs/qlstm_new/
Test at 8 qubits, T=32, 5 usual seeds: final rotation starting at angle 0 (final_init: zero) or at random (normal).
"""
import yaml

from make_grid import OUT

NEW = {"reupload": False, "final_rotation": True}
STARTS = {"zero": "zero", "random": "normal"}


def main():
    base = (OUT.parent / "qlstm_final" / "qlstm_RT_T32_n8_lr0.01.yaml").read_text()
    out = OUT.parent / "qlstm_new"
    out.mkdir(parents=True, exist_ok=True)
    for name, start in STARTS.items():
        c = yaml.safe_load(base)
        c["model"].update(NEW, final_init=start)
        c["experiment"], c["output_dir"] = f"qlstm_new_{name}_T32_n8_lr0.01", "results/runs_qlstm_new"
        (out / f"{c['experiment']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
        print("wrote", c["experiment"])


if __name__ == "__main__":
    main()
