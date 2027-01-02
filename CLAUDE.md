# QLSTM project: handoff notes for Claude Code

Master 2 Quantum ML course project 16 (Quantum LSTM): a QLSTM whose 4 gates are variational circuits
(PennyLane + PyTorch), compared with classical LSTM/QRNN baselines on UCI HAR (IMDB-64 optional).
The course handout (`master Projects-3.pdf`, pp. 47-49 for this project) is NOT in the repo; ask the user if needed.
Code lives in `03_CODE/` (see its README). Folder layout `01_REPORT ... 07_EXTRA` follows the handout.

**Full documentation:** `02_DOCUMENTATION/PROJECT_LOG.md` (everything done, all results, verified findings, compute notes) and
`02_DOCUMENTATION/ROADMAP.md` (step-by-step plan, ablation grids A-D, open decisions, deliverables). Read these first;
update them when results or decisions change. Key extra findings: each literal-skeleton gate equals
`sigmoid(cos(x0 + h0 + theta00))` (only qubit 0 matters, 7 of 8 weights dead); at 1 circuit layer the RZ weights have exactly
zero gradient (with more layers the last RZ layer stays dead; putting RZ before RY fixes it); in the `paper` encoding features = hidden = qubits is forced by the skeleton, so the
handout's qubit ablation (4/6/8) needs PCA to n features, hidden n, and LSTM twins with F = H = n.
No GPU: everything runs on the CPU of this laptop (i5-1135G7), decided 2026-12-22; ignore the CUDA code path.

## How the user wants to work
- Discuss the architecture/plan first; **do not train anything until the user says so**. Agree each step before doing it.
- Never add a co-author or Claude attribution line to commits or PRs. Commit/push only when asked.
- Follow the PDF skeleton first, then add our own modifications as clearly labelled steps.
- Test set is used ONCE at the end for all frozen models (`evaluate_test: true`); develop on validation only.
- Final protocol (agreed 2026-12-25): validation people are used for all design choices; once everything is frozen, retrain every final model
  (QLSTM, LSTM, QRNN) on train + validation people (21), then test once on the 9 test people. No early stopping there: fix the number of epochs
  beforehand from the development runs (agreed 2026-12-29: median best epoch over the seeds, per model; `configs/final/plan.json`, 27 models x 5 seeds, main table T=16). Refit the preprocessing on the 21 people.
- Scope: everything in the PDF. Noise: a simulated study first, then a small IBM Quantum run (changed 2026-12-26: classification only, trained 4-qubit model,
  free 10 minutes; ROADMAP A3 step 21b). Never put the IBM key in the repository.

## Decisions already made
- Data: split by person (validation people 1, 3, 15, 25, 27; test people are the official 9). Preprocessing order:
  per-channel z-score -> non-overlapping mean pooling (128 -> T) -> PCA to 4 features -> per-feature z-score,
  all fitted on training people only. Main setting T=16, 4 features.
- Training: Adam, lr 1e-2 for the LSTM (better than 1e-3 in all 12 comparisons; QLSTM also uses 1e-2), weight decay 1e-4, batch 64, plain shuffling (no participant sampler), early stopping.
- Runtime: 1 CPU thread per process, deterministic flags, at most 4 parallel processes (4 physical cores).
- Timings are only comparable on the same machine; record the device (saved in metrics.json).
- Simulator: PennyLane `default.qubit` + backprop (Lightning was ~12x slower on CPU; Qiskit won't help training speed).

## Status
- Done: data pipeline, classical LSTM grid (`results/runs_v2`, 5 seeds, 300 epochs, patience 30), majority baseline,
  metrics/aggregation tooling, optional CUDA support (untested on a real GPU), 56 passing tests (`tests/`).
- **LSTM baseline to use (lr 0.01, validation, 5 seeds; T=16/32/64):** F=H=4 89.9/91.0/89.1; F=H=6 95.4/93.5/93.4; F=H=8 95.3/96.2/95.0;
  hidden 2 at T=16 with F=4/6/8 (82/98/114 params, close to the QLSTM): 81.7/85.1/88.3. `results/runs_lstm_twins`.
- Older LSTM grid (lr 0.001, always 4 features), T=16: hidden 4 (190 params) 88.9 +- 1.4;
  hidden 6 90.6; hidden 8 91.8; hidden 16 93.7. Majority class 18.4.
- QLSTM `handout` (62 params) and `improved` (68 params) are implemented and tested (`configs/qlstm/`, settings there are
  provisional). `improved`, T=16, lr 0.001, 5 seeds: 76.6 +- 3.2 (LSTM hidden 2 gets 76.2 with the same settings).
  At lr 0.01: A (`improved`) 79.0 +- 6.8, B (ring CNOTs) 76.3 +- 1.5, so A stays the base design (PROJECT_LOG 6.10).
  1-seed pilot (100 epochs, batch 256, lr 0.01): improved 82.0, handout 48.9.
- **Previous QLSTM (2026-12-25, replaced, see "FROZEN QLSTM" below): RT = `improved` + data re-uploading (2 layers) + arctan, 100 params, 84.4 +- 3.1** (T=16, n=4, 5 seeds;
  config `configs/qlstm_design/qlstm_RT_T16_n4_lr0.01.yaml`). 1-layer version: T = `improved` + arctan, 68 params, 80.1 +- 1.1. PROJECT_LOG 6.11.
  Handout version with the same settings: 51.2 +- 0.4 (62 params, 5 seeds), the "before" row.
  RT at T=32: 81.0 +- 2.0, T=64: 83.1 +- 4.4 (no gain from longer sequences; T=16 stays the main setting). PROJECT_LOG 6.13.
  RT with 6 / 8 qubits (T=16): 88.0 +- 1.8 (144 params) / 88.3 +- 2.0 (188). LSTM hidden 3, almost the same size: 91.7 (156, F=6) / 91.0 (180, F=8),
  so no parameter-efficiency claim. PROJECT_LOG 6.14.
- `simulator: statevector` = exact batched simulator for 2+ layers. `simulator: formula` = exact closed form of the 1-layer circuit, far faster than PennyLane (default stays `pennylane`);
  identical predictions on the 5 trained models.
- **Results of 2026-12-26 (PROJECT_LOG 6.15-6.18):** best QLSTM = RT with 8 qubits, T=32: 91.6 +- 1.6 (188 params), a tie with the LSTM of the same size
  (91.2 +- 3.2, 180). 15-seed ablation at n=4: second layer +5.0, arctan +4.0, RZ first +3.3; re-uploading, start angles and RX memory show no clear effect.
  QRNN improved: 70.8 (4 qubits) / 72.4 (8). Circuit ideas, original Chen circuit and QRNN ablation: code ready, not trained yet.
- **FROZEN QLSTM (28 December, replaces RT; PROJECT_LOG 6.22):** RT + extra turn (`final_rotation`, random start), without re-uploading, 132/192/252 params for 4/6/8 qubits.
  Best: 6 qubits, T=16, 92.9 +- 0.9; 4 qubits, T=16: 88.5 +- 2.0. 8 qubits, T=64 still to run. Equal to the LSTM of the same size with 4 qubits, below it with 8.
  QRNN with the same circuit: 78.2 (4 qubits) / 82.1 (8), ablation done (6.24). Classical swap at every size (6.23): frozen design ahead at all 8 sizes, with more params.
  User decision: the one-at-a-time ablation is not repeated for the new design.
- QRNN (frozen circuit) complete at all 9 sizes (PROJECT_LOG 6.26): it loses 8 to 9 points from T=16 to T=64. T=64 was trained on a cloud computer without write access (`02_DOCUMENTATION/REMOTE_JOB.md`).
- Barren plateaus done (6.28 one circuit, 6.29 full QLSTM and QRNN): the last qubit halves its gradient variance per added qubit; the trained QRNN only uses its last 3 to 5 steps, the QLSTM all.
- IBM run done (6.30): 4-qubit QLSTM on ibm_kingston, 20 validation recordings, same class as the simulator in 20 of 20; then 6 and 8 qubits: 18 and 19 of 20 (6.33); 45 free seconds left. Key saved outside the repo (account name `qlstm`).
- Training times and depth (6.31) and simulated noise at 4, 6, 8 qubits (6.32) done: near IBM noise every model loses under 2 points; the QRNN is more fragile than the QLSTM.
- **FINAL TEST DONE (29 December, once; PROJECT_LOG 6.34, `results/final_test/`, `scripts/final_stats.py`).** T=16, n=4/6/8: QLSTM 80.9/85.8/86.8, LSTM 82.4/88.1/88.2, QRNN 69.5/72.3/74.9.
  LSTM slightly ahead, QLSTM far ahead of the QRNN at all 9 sizes. No more training (user decision); never change the models or run the test again. First report draft in `01_REPORT/`, a new version is planned.
- **Added after the final test (30 December; PROJECT_LOG 6.37-6.39, all in the report):** fair classical block (QLSTM clearly better with 4 qubits only), QRNN with a trainable scale (longer memory, no clear gain),
  cross-validation over 30 people (n=6, T=16: QLSTM 1.1 points below the LSTM). No more training. Next: technical documentation, slides, demo notebook, video, `.rar`.
- **Every finished run in one table:** `03_CODE/results/ALL_RESULTS.md` (`python scripts/all_results.py` after new results). No result is deleted: all of them are used in the report.
- **Two computers:** the second PC (Windows) follows `02_DOCUMENTATION/SECOND_PC.md`, only trains, and pushes to the branch `pc2-results`, never to `main`.
- **Current plan and next steps: ROADMAP section A3** (chronological, main/optional; deadline 4 January 2027). Sizes: `paper` 4q/1 layer = 62 params, 5 layers = 190;
  `concat_linear` 4q/1 layer = 286 params (only 32 quantum).

## Known issues / planned next steps
- Agreed models (2026-12-22, replaces the S0-S4 ladder): 1) `handout` = literal skeleton; 2) `improved` = five changes, each a config
  option: `readout: all`, `rot_order: rz_ry`, `memory_axis: RX`, `gate_range: learned` (sigmoid(k*<Z>+b)), `init_std: 1.0`;
  3) `concat_linear` (286 params, only 32 quantum). Since 2026-12-25 the main model is RT (see Status); ablation: RT minus one change at a time.
- Classical-swap control: done (PROJECT_LOG 6.20). A version without CNOTs was dropped by the user.
- Timing: batch 256 is ~4x faster per epoch than batch 64 on CPU (overhead-dominated). Use the same batch size for LSTM twins.
- Later: barren-plateau analysis, simulated noise, IMDB-64, 5 seeds for main rows, final test evaluation, report (15-20 p),
  technical doc (8-12 p), slides, demo video, `.rar` packaging.

## Setup
On this laptop the venv is one level above the project: `/home/louey/Desktop/python/.venv/bin/python` (exact pinned versions installed).
On a new machine: Dataset is git-ignored: put `UCI HAR Dataset/` in the project root (link in `05_DATASETS/dataset_links.md`).
`cd 03_CODE`, create a venv, `pip install -r requirements.txt`, run the tests.
