"""Is the missing trainable scale the reason for the short memory of the QRNN (B1)?  python scripts/make_qrnn_scale.py -> configs/qrnn_scale/
Same QRNN with h_t = tanh(k <Z> + b), one k (start 3) and one b (start 0) for all slots; T=16, 4, 6, 8 qubits, 5 usual seeds, nothing tuned.
Decided after the final test of the other models. Validation people only; compared with results/runs_qrnn/qrnn_new_* (same seeds, paired).
"""
import yaml

from loss_gradients import ROOT, config


def main():
    out = ROOT / "configs/qrnn_scale"
    out.mkdir(parents=True, exist_ok=True)
    for n in (4, 6, 8):
        c = config("QRNN", n, 16)
        c["model"].update(memory_range="learned", memory_scale=3.0)
        c["experiment"], c["output_dir"] = f"qrnn_scale_T16_n{n}_lr0.01", "results/runs_qrnn_scale"
        (out / f"{c['experiment']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
        print("wrote", c["experiment"])


if __name__ == "__main__":
    main()
