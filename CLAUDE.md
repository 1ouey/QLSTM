# QLSTM project: handoff notes for Claude Code

Master 2 Quantum ML course project 16 (Quantum LSTM): a QLSTM whose 4 gates are variational circuits
(PennyLane + PyTorch), compared with classical LSTM/QRNN baselines on UCI HAR (IMDB-64 optional).
The course handout (`master Projects-3.pdf`, pp. 47-49 for this project) is NOT in the repo; ask the user if needed.
Code lives in `03_CODE/` (see its README). Folder layout `01_REPORT ... 07_EXTRA` follows the handout.

**Full documentation:** `02_DOCUMENTATION/PROJECT_LOG.md` (everything done, all results, verified findings, compute notes) and
`02_DOCUMENTATION/ROADMAP.md` (step-by-step plan, ablation grids A-D, open decisions, deliverables). Read these first;
update them when results or decisions change. Key extra findings: each literal-skeleton gate equals
`sigmoid(cos(x0 + h0 + theta00))` (only qubit 0 matters, 7 of 8 weights dead); at 1 circuit layer the RZ weights have exactly
zero gradient (RZ matters from 2 layers); in the `paper` encoding features = hidden = qubits is forced by the skeleton, so the
handout's qubit ablation (4/6/8) needs PCA to n features, hidden n, and LSTM twins with F = H = n. The CUDA fix for `circuits.py`
was made on the second PC and may not be pushed yet (check `git log` before redoing it).

## How the user wants to work
- Discuss the architecture/plan first; **do not train anything until the user says so**.
- Never add a co-author or Claude attribution line to commits or PRs. Commit/push only when asked.
- Follow the PDF skeleton first, then add our own modifications as clearly labelled steps.
- Test set is used ONCE at the end for all frozen models (`evaluate_test: true`); develop on validation only.
- Scope: everything in the PDF except the IBM hardware run (replace by a simulated noise study).

## Decisions already made
- Data: split by person (validation people 1, 3, 15, 25, 27; test people are the official 9). Preprocessing order:
  per-channel z-score -> non-overlapping mean pooling (128 -> T) -> PCA to 4 features -> per-feature z-score,
  all fitted on training people only. Main setting T=16, 4 features.
- Training: Adam, lr 1e-3, weight decay 1e-4, batch 64, plain shuffling (no participant sampler), early stopping.
- Runtime: 1 CPU thread per process, deterministic flags, at most 4 parallel processes (4 physical cores).
- Timings are only comparable on the same machine; record the device (saved in metrics.json).
- Simulator: PennyLane `default.qubit` + backprop (Lightning was ~12x slower on CPU; Qiskit won't help training speed).

## Status
- Done: data pipeline, classical LSTM grid (`results/runs_v2`, 5 seeds, 300 epochs, patience 30), majority baseline,
  metrics/aggregation tooling, optional CUDA support (untested on a real GPU), 9 passing tests (`python 03_CODE/tests/test_basics.py`).
- Frozen classical baseline (validation accuracy, mean +- std over 5 seeds), T=16: hidden 4 (190 params) 88.9 +- 1.4;
  hidden 6 90.6; hidden 8 91.8; hidden 16 93.7. Majority class 18.4. Longer T did not help (mostly under-training earlier).
- QLSTM code exists (`src/quantum/`) but is UNTRAINED. Sizes: `paper` 4q/1 layer = 62 params, 5 layers = 190;
  `concat_linear` 4q/1 layer = 286 params (only 32 quantum).

## Known issues / planned next steps (QLSTM "ladder")
- Literal PDF skeleton reads only qubit 0 -> scalar gates broadcast over the hidden vector, so the hidden state collapses
  to identical values (effective hidden size 1). Plan: S0 literal skeleton (add `readout: qubit0|all` option + a test that
  shows the collapse) -> S1 vector gates (all-qubit readout, what `paper` does now) -> S2 gate scale `sigmoid(k*<Z>)`
  (gates are otherwise limited to 0.27-0.73) -> S3 `concat_linear` -> S4 more layers/qubits (4/6/8, features = hidden = qubits).
- Need LSTM twins with features = hidden = 6 and 8 (not in the current grid), a classical-swap control, and a QRNN baseline.
- Timing: batch 256 is ~4x faster per epoch than batch 64 on CPU (overhead-dominated); benchmark GPU with
  `scripts/benchmark_device.py` before relying on it. Use the same batch size for LSTM twins.
- Later: barren-plateau analysis, simulated noise, IMDB-64, 5 seeds for main rows, final test evaluation, report (15-20 p),
  technical doc (8-12 p), slides, demo video, `.rar` packaging.

## Setup on a new machine
Dataset is git-ignored: put `UCI HAR Dataset/` in the project root (link in `05_DATASETS/dataset_links.md`).
`cd 03_CODE`, create a venv, `pip install -r requirements.txt` (CUDA torch build separately if using a GPU), run the tests.
