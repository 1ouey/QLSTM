"""New design (RT without re-uploading, plus the final rotation, random start) at the sizes not trained yet.
    python scripts/make_qlstm_sizes.py  -> configs/qlstm_sizes/
Existing: 4 qubits, T=16 (results/runs_qlstm_combos/qlstm_once_final_*) and 8 qubits, T=32 (results/runs_qlstm_new/qlstm_new_random_*).
"""
import yaml

from make_grid import OUT
from make_qlstm_new import NEW, STARTS

SIZES = [(6, 32), (6, 16), (8, 16), (4, 32), (4, 64), (6, 64), (8, 64)]       # (qubits, T)


def main():
    out = OUT.parent / "qlstm_sizes"
    out.mkdir(parents=True, exist_ok=True)
    for n, steps in SIZES:
        c = yaml.safe_load((OUT.parent / "qlstm_final" / f"qlstm_RT_T{steps}_n{n}_lr0.01.yaml").read_text())
        c["model"].update(NEW, final_init=STARTS["random"])
        c["experiment"], c["output_dir"] = f"qlstm_new_random_T{steps}_n{n}_lr0.01", "results/runs_qlstm_sizes"
        (out / f"{c['experiment']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))


if __name__ == "__main__":
    main()
