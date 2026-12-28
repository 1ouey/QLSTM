"""Write the LSTM configs matched to the QLSTM sizes to configs/lstm_twins/ :  python scripts/make_lstm_twins.py

features = hidden = n (n = 4, 6, 8, same as the QLSTM qubits) at T = 16, 32, 64, plus hidden 2 (similar parameter
count to the QLSTM) at T = 16.
Hidden 3 with 4, 6 and 8 features (132, 156 and 180 params, closest to the final QLSTM: 100, 144 and 188) at T = 16,
and with 8 features at T = 32, at lr 0.01 only. Around the new QLSTM (132, 192, 252): F4 H3, F6 H3 / H4, F8 H4 at T = 16, 32, 64. Learning rates 0.001 and 0.01; everything else as in make_grid.py.
F4 H4 at 0.001 is not repeated: it is configs/grid/lstm_T{16,32,64}_h4 (results/runs_v2).
Run with:  python scripts/run_grid.py --dir lstm_twins
"""
import yaml

from make_grid import OUT, STEPS, base

TWINS = OUT.parent / "lstm_twins"


def main():
    TWINS.mkdir(parents=True, exist_ok=True)
    jobs = [(t, n, n) for t in STEPS for n in (4, 6, 8)] + [(16, f, 2) for f in (4, 6, 8)] + [(16, f, 3) for f in (4, 6, 8)] + [(32, 8, 3)] \
        + [(t, f, 4) for t in STEPS for f in (6, 8)] \
        + [(t, f, 3) for t in (32, 64) for f in (4, 6)]                 # sizes of the new QLSTM: 132 (F4 H3), 192 (F6: 156 / 222), 252 (F8 H4: 254)
    count = 0
    for t, f, h in jobs:
        for lr in (0.001, 0.01):
            if (f, h, lr) == (4, 4, 0.001) or (h, lr) == (3, 0.001) or (f > h == 4 and lr == 0.001):
                continue
            c = base(f"lstm_T{t}_f{f}_h{h}_lr{lr}", t, {"type": "lstm", "hidden_size": h})
            c["data"]["n_features"], c["train"]["lr"], c["output_dir"] = f, lr, "results/runs_lstm_twins"
            (TWINS / f"{c['experiment']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
            count += 1
    print(f"wrote {count} configs to {TWINS}")


if __name__ == "__main__":
    main()
