"""RTF = RT (final QLSTM so far) + final rotation, the winner of the screening with 4 and 6 qubits.   python scripts/make_qlstm_rtf.py
configs/qlstm_confirm/ : RTF and the runner-up (Z and X + strength per slot), T=16, 4 qubits, usual split, seeds 101-110
                         (reference with the same seeds: results/runs_qlstm_seeds/qlstm_RT_full_*)
configs/qlstm_rtf/     : RTF at the other sizes, 5 usual seeds (references: results/runs_qlstm_final). Laptop: *_n8_*, second PC: *_n[46]_*
"""
import yaml

from make_grid import OUT
from make_qlstm_ideas import FINAL, SLOT, ZX


def write(folder, name, model, n, steps):
    c = yaml.safe_load((OUT.parent / "qlstm_design" / "qlstm_RT_T16_n4_lr0.01.yaml").read_text())
    c["model"].update({"n_qubits": n, "hidden_size": n * (1 + ("readout" in model)), **model})
    c["data"].update({"n_features": n, "n_steps": steps})
    c["experiment"], c["output_dir"] = f"{name}_T{steps}_n{n}_lr0.01", f"results/runs_{folder}"
    out = OUT.parent / folder
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{c['experiment']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))


if __name__ == "__main__":
    write("qlstm_confirm", "qlstm_RTF", FINAL, 4, 16)
    write("qlstm_confirm", "qlstm_ZXS", {**ZX, **SLOT}, 4, 16)
    for n, steps in ((8, 32), (8, 16), (6, 16), (6, 32), (4, 32), (4, 64)):
        write("qlstm_rtf", "qlstm_RTF", FINAL, n, steps)
