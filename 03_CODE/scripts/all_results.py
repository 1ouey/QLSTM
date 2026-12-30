"""One table with every finished run in results/, grouped by folder and experiment.   python scripts/all_results.py  -> results/ALL_RESULTS.md"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent.parent / "results"
ABOUT = {
    "pilot": "First 1-seed pilot (100 epochs, batch 256). Log 6.6",
    "runs": "First LSTM grid, under-trained, superseded by runs_v2",
    "runs_v2": "LSTM grid, lr 0.001, 4 features. Log 5",
    "runs_lstm_twins": "LSTMs with the same inputs or the same number of weights as the QLSTMs",
    "runs_qlstm": "First 5-seed QLSTM runs. Log 6.8",
    "runs_qlstm_design": "Design steps: A = improved, B = ring CNOTs, H = handout, R = re-uploading, T = arctan, RT = both. Log 6.10-6.12",
    "runs_qlstm_final": "RT at the other sizes. Log 6.13-6.15",
    "runs_qlstm_ablation": "RT minus one change, 5 seeds. Log 6.16",
    "runs_qlstm_seeds": "RT and its ablation, 10 more seeds. Log 6.16",
    "runs_qlstm_ideas_n4": "Screening of circuit ideas, 4 qubits. **Accuracy on people held out of the 16 training people**, not comparable with the other tables. Log 6.18",
    "runs_qlstm_ideas_n6": "Screening of circuit ideas, 6 qubits. Same remark. Log 6.18",
    "runs_qlstm_confirm": "Confirmation of the two best ideas, 10 seeds. Log 6.19",
    "runs_qlstm_rtf": "RTF = RT + extra turn, other sizes. Log 6.19",
    "runs_qlstm_chen": "Circuit of the original QLSTM paper. Log 6.19",
    "runs_qrnn": "QRNN; new = circuit of the frozen QLSTM. Log 6.17, 6.24",
    "runs_rnn_twins": "Classical RNN about the size of the QRNN. Log 6.25",
    "runs_qrnn_new_ablation": "New QRNN with one change at a time. Log 6.24",
    "runs_swap": "Circuits replaced by a classical block. Log 6.20, 6.23",
    "runs_swap_fair": "Fairer classical block, added after the final test. Log 6.37",
    "runs_qrnn_scale": "QRNN with a trainable scale and offset, added after the final test. Log 6.38",
    "runs_qlstm_combos": "Extra turn combinations (new design), 10 seeds. Log 6.21",
    "runs_qlstm_new": "New design, 8 qubits, T=32, extra turn starting at 0 or at random (random = frozen). Log 6.22",
    "runs_qlstm_sizes": "Frozen design at the other sizes. Log 6.22",
}


def main():
    groups = defaultdict(lambda: defaultdict(list))
    for f in sorted(f for f in RES.rglob("metrics.json") if f.parent.parent not in (RES / "final", RES / "crossval")):   # these have no validation score
        parts = f.relative_to(RES).parts
        groups[parts[0]]["/".join(parts[1:-1]).rsplit("_s", 1)[0]].append(json.loads(f.read_text(encoding="utf-8")))
    total = sum(len(r) for g in groups.values() for r in g.values())
    out = ["# Every finished run", "",
           "Written by `scripts/all_results.py`; run it again after new results. Accuracy and macro F1 in %, mean +- standard deviation over the seeds, on validation people.",
           "The 9 test people are not used here (final test: `results/final_test/`; cross-validation over 30 people: `results/crossval/`). Explanations: `02_DOCUMENTATION/PROJECT_LOG.md`.", "", f"Total: {total} runs."]
    for g in sorted(groups, key=lambda g: list(ABOUT).index(g) if g in ABOUT else 99):
        out += ["", f"## `{g}`", ABOUT.get(g, ""), "", "| Experiment | Weights | Seeds | Accuracy | Macro F1 | Epochs run (mean) |", "|---|---|---|---|---|---|"]
        for name, runs in sorted(groups[g].items()):
            a, f1 = ([100 * r["val"][k] for r in runs] for k in ("accuracy", "macro_f1"))
            ep = [r["epochs_run"] for r in runs if "epochs_run" in r]
            seeds = ", ".join(str(s) for s in sorted(r["seed"] for r in runs))
            out.append(f"| {name} | {runs[0].get('n_params', '-')} | {len(runs)} ({seeds}) | {np.mean(a):.1f} +- {np.std(a):.1f} | "
                       f"{np.mean(f1):.1f} +- {np.std(f1):.1f} | {np.mean(ep):.0f} |" if ep else
                       f"| {name} | - | {len(runs)} | {np.mean(a):.1f} | {np.mean(f1):.1f} | - |")
    (RES / "ALL_RESULTS.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(total, "runs in", len(groups), "folders")


if __name__ == "__main__":
    main()
