"""Does the QRNN need a trainable k and b, h_t = tanh(k <Z> + b)? 4 qubits, T=16 and 64. Writes configs/qrnn_kb/ :  python scripts/make_qrnn_kb.py
Reference with the same seeds: results/runs_qrnn/qrnn_new_*.
Not run (user decision, 28 December): in the QLSTM k and b belong to the gates, its memory circuit has none either, so the QRNN stays as it is.
"""
import yaml

from make_grid import OUT


def main():
    out = OUT.parent / "qrnn_kb"
    out.mkdir(parents=True, exist_ok=True)
    for steps in (16, 64):
        c = yaml.safe_load((OUT.parent / "qrnn" / f"qrnn_new_T{steps}_n4_lr0.01.yaml").read_text())
        c["model"]["memory_range"] = "learned"
        c["experiment"], c["output_dir"] = f"qrnn_kb_T{steps}_n4_lr0.01", "results/runs_qrnn_kb"
        (out / f"{c['experiment']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))


if __name__ == "__main__":
    main()
