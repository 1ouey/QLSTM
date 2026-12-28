"""Plain RNNs about the size of the QRNN, T=16, 32, 64. Writes configs/rnn_twins/ :  python scripts/make_rnn_twins.py
F4 H3: 51 weights (QRNN with 4 qubits: 54) ; F8 H5: 111 (QRNN with 8 qubits: 102). Same data and training settings as the QRNN.
"""
import yaml

from make_grid import OUT, STEPS, base

TWINS = OUT.parent / "rnn_twins"


def main():
    TWINS.mkdir(parents=True, exist_ok=True)
    for steps, f, h in [(t, f, h) for t in STEPS for f, h in ((4, 3), (8, 5))]:
        c = base(f"rnn_T{steps}_f{f}_h{h}_lr0.01", steps, {"type": "rnn", "hidden_size": h})
        c["data"]["n_features"], c["train"]["lr"], c["output_dir"] = f, 0.01, "results/runs_rnn_twins"
        (TWINS / f"{c['experiment']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))


if __name__ == "__main__":
    main()
