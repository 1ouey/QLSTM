"""Combinations never trained before (2026-12-27), 4 qubits, T=16, usual split, seeds 101-110:  python scripts/make_qlstm_combos.py
Same seeds already done: RT (runs_qlstm_seeds/qlstm_RT_full_*), RT without re-uploading (.../qlstm_RT_no_reupload_*),
RTF = re-uploading + final rotation with a random start (runs_qlstm_confirm/qlstm_RTF_*).
"""
import yaml

from make_grid import OUT

FINAL, ZERO, ONCE = {"final_rotation": True}, {"final_init": "zero"}, {"reupload": False}
ZX = {"readout": "zx", "extra_angle": "memory", "hidden_size": 8}
COMBOS = {"once_final": {**ONCE, **FINAL},                                 # new design, random start
          "once_final_zero": {**ONCE, **FINAL, **ZERO},                    # new design, zero start
          "reupload_final_zero": {**FINAL, **ZERO},
          "once_final_zero_zx": {**ONCE, **FINAL, **ZERO, **ZX}}


def main():
    out = OUT.parent / "qlstm_combos"
    out.mkdir(parents=True, exist_ok=True)
    for name, change in COMBOS.items():
        c = yaml.safe_load((OUT.parent / "qlstm_design" / "qlstm_RT_T16_n4_lr0.01.yaml").read_text())
        c["model"].update(change)
        c["experiment"], c["output_dir"] = f"qlstm_{name}_T16_n4_lr0.01", "results/runs_qlstm_combos"
        (out / f"{c['experiment']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    print(f"wrote {len(COMBOS)} configs to {out}")


if __name__ == "__main__":
    main()
