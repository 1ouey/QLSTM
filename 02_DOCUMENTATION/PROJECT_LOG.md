# Project log: Quantum LSTM (Project 16), UCI HAR

What has been done, why, and what we measured. Written 2026-12-20. Companion file: `ROADMAP.md` (what comes next).
Status labels used below: **verified** = measured or tested in this repo; **reported** = measured on another machine and
relayed to us, not reproduced here; **hypothesis** = plausible explanation, not tested.

## 1. Goal and requirements (from the course handout, Project 16, pp. 47-49)
Implement a Quantum LSTM (QLSTM) whose four gates (input, forget, output, cell candidate) are small variational quantum
circuits (VQCs), and compare it with a classical LSTM on UCI HAR (or IMDB with 64 tokens).

MVP (minimum): load and preprocess HAR (16 time steps, PCA to 4 features); QLSTM with 4 qubits, 4 VQCs, 1 layer each;
train with Adam + cross-entropy; compare with a classical LSTM on the same data; report accuracy, F1, training time
("wall-clock per epoch") and circuit depth ("number of gates per circuit" in the handout's metric table).

Extensions listed: QLSTM vs QRNN vs LSTM; ablation on qubits (4, 6, 8); ablation on time steps (16, 32, 64);
IBM hardware run (we replace it by a simulated noise study); barren-plateau analysis (gradient variance vs qubits).
General rule in the handout: compare with a classical baseline, a trivial (majority-class) baseline, and the model at
different sizes; "the delta is what matters, not the raw accuracy". The handout is silent about batch size, learning rate,
epochs, seeds, GPU/CPU, and the hidden size of the classical LSTM, so those choices are ours and must be justified in the report.

Scope decision: everything in the handout except the IBM hardware run.

## 2. Working rules agreed
- Follow the handout's code skeleton first; then add our own modifications one at a time, each labelled and measured.
- Discuss designs before training. Develop on validation only; the **test set is used once, at the end**, for all frozen models.
- Subject-independent evaluation: validation and test people never appear in training.
- Report parameter counts next to every accuracy; mean +- std over seeds for main results.
- No co-author/attribution lines in commits (the course grades individual Git contributions).

## 3. Data and preprocessing (verified)
- UCI HAR raw inertial signals: 9 channels x 128 steps, 6 classes. Train 7,352 sequences (21 people), official test
  2,947 (9 other people: 2, 4, 9, 10, 12, 13, 18, 20, 24).
- Split of the training people by `GroupShuffleSplit(test_size=0.2, seed=42)`: 5,551 train (16 people) / 1,801 validation
  (people 1, 3, 15, 25, 27). Same split as the earlier classical project in `python/QLSTM_project`.
- Pipeline (all statistics fitted on training people only): per-channel z-score on raw steps -> non-overlapping mean pooling
  (128 -> T in {16, 32, 64}) -> PCA to 4 features -> per-feature z-score. Optional `use_pca: false` keeps all 9 channels.
- Variance kept by the 4 PCA features: T=16 72.9% (components 35.9 / 14.9 / 12.7 / 9.4 %), T=32 69.9%, T=64 68.3%.
  Variance kept is a description, not a predictor of accuracy (hypothesis: the discarded part may hold label-relevant detail).
- Class balance: train 16.0 / 14.4 / 13.4 / 17.9 / 19.0 / 19.4 % (walk, up, down, sit, stand, lay); validation 18.8 / 15.3 / 13.4 /
  16.3 / 17.8 / 18.4 %. The majority baseline predicts "laying" (largest training class) and scores 18.4% on validation.
- Test-loading path checked without evaluating any model: shapes (2947, T, 4), people disjoint from train/val, features finite.
- A random per-class split was rejected on purpose: HAR windows overlap by 50%, so mixing people would leak near-duplicate
  windows and not test generalisation to new people.
- Participant-balanced sampler (inherited from the old project) was dropped: not in the handout, participants have similar
  amounts of data; plain shuffling is used.

## 4. Code map (`03_CODE/`)
| Path | Purpose |
|---|---|
| `src/data/har.py` | loading, split by person, `HARPreprocessor`, loaders |
| `src/classical/lstm.py`, `majority.py` | LSTM baseline (1 layer + linear head on last hidden state), majority baseline |
| `src/quantum/circuits.py` | gate circuit (RY encoding, RY/RZ layers, CNOT chain, <Z> readout), `circuit_stats` |
| `src/quantum/qlstm_cell.py` | QLSTM cell/classifier with encodings `paper` and `concat_linear` |
| `src/training/train.py` | Adam + cross-entropy, early stopping, accuracy / macro-F1 / OvR AUC / confusion / per-person accuracy |
| `src/analysis/aggregate.py` | mean +- std tables over seeds |
| `scripts/make_grid.py`, `run_grid.py`, `run_experiment.py` | config generation, parallel runner (<=4 processes, 1 thread each), single run |
| `scripts/benchmark_device.py`, `src/utils.py` | CPU/CUDA timing and device handling |
| `tests/test_basics.py` | 9 tests (preprocessing order and train-only statistics, metrics, early stopping, determinism, device, grid) |
Runtime: 1 CPU thread per process, deterministic torch flags, device and versions saved in every `metrics.json`.

## 5. Classical LSTM baseline (verified)
Model: 1-layer LSTM (features -> hidden) + linear head on the last hidden state; parameters = 4(F*H + H^2 + 2H) + 6H + 6.
Protocol: Adam lr 1e-3, weight decay 1e-4, batch 64, plain shuffling, early stopping on validation loss, best-weights restore,
validation only, test set untouched.

### 5.1 First grid (superseded): 100 epochs, patience 15, 3 seeds
Under-trained: several small models hit the epoch cap or stopped on a plateau (e.g. T32/h6 seed 7 stopped at epoch 38 with 73%).
It suggested "longer sequences hurt" and a 84.0 +- 4.4% main row; most of that was an under-training artefact.

### 5.2 Rerun (the frozen baseline): up to 300 epochs, patience 30, 5 seeds (42, 7, 123, 2024, 99); results in `03_CODE/results/runs_v2/`
Validation, 4 PCA features, mean +- std over 5 seeds (1 of 60 runs reached the 300-epoch cap).

| Config | Params | Accuracy | Macro-F1 | AUC | Best epochs |
|---|---|---|---|---|---|
| T16 h4 (main row) | 190 | 88.94 +- 1.42 | 88.43 +- 1.59 | 0.9853 | 256, 298, 135, 139, 196 |
| T16 h6 | 330 | 90.61 +- 1.49 | 90.34 +- 1.43 | 0.9883 | 70, 75, 73, 121, 59 |
| T16 h8 | 502 | 91.84 +- 1.61 | 91.64 +- 1.62 | 0.9919 | 68, 84, 127, 109, 80 |
| T16 h16 | 1,510 | 93.66 +- 0.87 | 93.52 +- 0.88 | 0.9936 | 54, 63, 48, 40, 50 |
| T32 h4 | 190 | 87.63 +- 3.45 | 87.07 +- 3.79 | 0.9814 | 103, 168, 187, 164, 95 |
| T32 h6 | 330 | 89.67 +- 1.82 | 89.32 +- 2.12 | 0.9878 | 156, 63, 109, 105, 183 |
| T32 h8 | 502 | 91.07 +- 1.45 | 90.74 +- 1.46 | 0.9893 | 81, 79, 128, 47, 72 |
| T32 h16 | 1,510 | 92.43 +- 1.04 | 92.16 +- 1.05 | 0.9907 | 37, 93, 35, 31, 92 |
| T64 h4 | 190 | 80.64 +- 2.55 | 79.66 +- 2.88 | 0.9638 | 67, 175, 80, 65, 107 |
| T64 h6 | 330 | 83.99 +- 6.16 | 83.59 +- 6.30 | 0.9726 | 82, 46, 24, 106, 159 |
| T64 h8 | 502 | 92.08 +- 1.05 | 91.91 +- 1.09 | 0.9906 | 102, 124, 134, 80, 95 |
| T64 h16 | 1,510 | 93.03 +- 1.92 | 92.94 +- 1.86 | 0.9920 | 92, 44, 79, 55, 131 |
| Majority class | 0 | 18.38 | 5.18 | 0.5000 | - |

Seconds per run: 17-51 (1 thread, up to 4 concurrent runs). First grid vs rerun (accuracy): T16 h4 84.0 -> 88.9, T32 h4 83.1 -> 87.6,
T64 h4 78.9 -> 80.6, T64 h16 89.0 -> 93.0; configs with hidden >= 8 changed little.

### 5.3 What the baseline shows
- Capacity helps most between hidden 4 and 6 at T=16 (88.9 -> 90.6 -> 91.8 -> 93.7). Seed spread is largest for the small models.
- Sequence length: for hidden >= 8 T makes little difference; hidden 4 and 6 are worse at T=64. T=16 is also cheapest for the QLSTM
  (cost grows linearly with T). Why small models suffer at T=64 is untested (hypotheses: noisier averaged inputs, harder optimisation).
- Per-class recall, main row T16 h4 (rerun, mean over 5 seeds; walk/up/down/sit/stand/lay): 0.95 / 0.82 / 0.77 / 0.95 / 0.88 / 0.94.
  Main confusions (counts summed over 5 seeds): standing->sitting 195, downstairs->upstairs 203, upstairs->walking 166, laying->sitting 62.
  Upstairs recall is much lower at T64 h4 (0.39). The first grid had made upstairs look worse (0.62) at T16 h4 because of under-training.
- Per-person accuracy, main row: person 1 93.8%, 3 84.2%, 15 94.1%, 25 77.5%, 27 96.8% (person 25 is hardest). The validation mean depends on who is in the set.
- Whether PCA limits accuracy is untested. Evidence: all models at a given T share the same 4 features yet reach 93% with enough capacity, so
  the information is present; an early (old preprocessing order, single seed) run without PCA reached ~91% at hidden 4, but it is not reliable.

## 6. QLSTM implementation and analysis (code verified; **no QLSTM has been trained**)
Cell: gates `i, f, o = sigmoid(VQC(...))`, `c~ = tanh(VQC(...))`, `c_t = f*c_{t-1} + i*c~`, `h_t = o*tanh(c_t)`, linear head on last `h`.
Circuit: RY encoding, then L layers of (RY, RZ on every qubit; CNOT chain 0-1, 1-2, ...), readout <Z> on every qubit (our choice, see 6.2).
Simulator: PennyLane `default.qubit`, backprop. Weights initialised N(0, 0.1^2).

### 6.1 Parameter counts (verified by instantiation)
| Encoding | Qubits | Layers | Total | Quantum | Classical | Depth | Gates |
|---|---|---|---|---|---|---|---|
| `paper` | 4 | 1 | 62 | 32 | 30 | 7 | 19 |
| `paper` | 4 | 5 | 190 | 160 | 30 | 23 | 63 |
| `paper` | 6 | 1 | 90 | 48 | 42 | 9 | 29 |
| `paper` | 8 | 1 | 118 | 64 | 54 | 11 | 39 |
| `concat_linear` | 4 | 1 | 286 | 32 | 254 | 6 | 15 |
| `concat_linear` | 4 | 5 | 414 | 160 | 254 | 22 | 59 |
| `concat_linear` | 6 | 1 | 570 | 48 | 522 | 8 | 23 |
| `concat_linear` | 8 | 1 | 950 | 64 | 886 | 10 | 31 |
`concat_linear` (hidden decoupled from qubits; F features, H hidden, n qubits): per gate Linear(F+H -> n) before and Linear(n -> H) after the circuit.
Example, F=H=4, 1 layer: 144 + 80 (linear) + 32 (circuit) + 30 (head) = 286. Each circuit layer adds 8n weights (32 at n=4).
The 5-layer `paper` model has exactly 190 parameters, equal to LSTM hidden 4. Other `concat_linear` sizes with F=H=4: 2 qubits 166/182/198 and
3 qubits 226/250/274 params for 1/2/3 layers. LSTM twins with F=H=6 and 8 have about 378 and 630 params (formula, not yet instantiated).

### 6.2 Findings about the handout's skeleton (verified numerically)
1. The skeleton reads only qubit 0, so each gate is a scalar broadcast over the hidden vector. With `c0 = 0` all hidden elements stay
   identical (effective hidden size 1); any initial differences shrink geometrically (the forget gate is at most 0.73). The skeleton also has
   no classifier and uses NumPy (not trainable as written).
2. Qubit 0 is only ever a CNOT control, `RZ` does not change a Z measurement, and the two `RY` encodings add: each skeleton gate equals
   `sigmoid(cos(x_t[0] + h_prev[0] + theta[0,0]))`. Only 1 of 8 weights per gate has a non-zero gradient; only feature 0 and hidden element 0 are used.
   Consequence: the qubit ablation of the literal skeleton is trivial (qubits beyond the first never matter).
3. With all-qubit readout (our `paper`/S1), output k equals `prod_{i<=k} cos(x_i + h_i + theta_i0)` (matches the circuit to 1e-16). At **1 layer the
   16 RZ weights (of 32) have exactly zero gradient**; RZ becomes useful from 2 layers (the second layer follows the CNOTs). Same for `concat_linear` at 1 layer.
4. `sigmoid(<Z>)` limits gates to [0.27, 0.73] when no classical layer follows the circuit, so the forget gate cannot retain memory
   (0.73^16 ~ 0.006). Planned fix: `sigmoid(k * <Z>)`.
5. `RY(x)` then `RY(h)` on one qubit is `RY(x+h)`: in `paper` mode the circuit cannot tell input from memory.

### 6.3 Our own choices (untested): all-qubit readout (needed for a vector hidden state), weight init std 0.1, `concat_linear` structure
(common in QLSTM implementations; the original paper's exact structure should be re-checked before writing the report), features = hidden = qubits in the grid.

### 6.4 Only smoke-tested
One epoch of the 4-qubit `concat_linear` model (old preprocessing): 23% validation accuracy, ~34 s/epoch. No QLSTM result exists yet.

## 7. Compute notes
- Laptop (i5-1135G7, 4 cores), 1 thread, QLSTM `paper` 4 qubits, T=16 (verified): batch 64 ~0.49 s/batch (~42 s/epoch); batch 256 ~0.53 s/batch (~11.5 s/epoch).
  PennyLane `lightning.qubit` was ~12x slower here (tiny circuits are overhead-bound). Qiskit Aer would not speed up training (reasons: per-operation overhead, no autograd).
- Second PC with an RTX 3060 Ti (**reported**, seconds per full epoch, CPU vs CUDA, 1 thread): `paper` 4q b64 57.7 / 93.4, b256 18.3 / 25.0, b1024 8.1 / 6.3;
  `concat_linear` 4q b64 50.1 / 83.5, b256 15.4 / 20.5, b1024 6.5 / 5.1; `paper` 6q b64 101.3 / 153.1, b256 44.0 / 36.6, b1024 30.8 / 9.2;
  `paper` 8q b64 213.6 / 201.2, b256 147.4 / 49.5, b1024 150.9 / 69.2 (noisy). CPU and CUDA agree on loss and gradients to ~3e-8.
  The CUDA fix (build the initial |0...0> state on the input device in `circuits.py`) exists on that PC but is **not yet in the repo**.
- Interpretation: GPU cost per batch is ~constant (launch overhead); it wins only for >= 6 qubits with large batches. Cost grows linearly with T.
  Training times in the report must come from one fixed device; accuracy does not depend on the device.
- Idea (untested): a PyTorch simulator specialised to our ansatz (build the trainable unitary once per optimizer step, prepare the product-state encoding
  analytically) could remove most overhead; it would be validated against PennyLane, and final reported numbers computed through PennyLane.

## 8. Mistakes and corrections along the way
- First LSTM grid was under-trained; superseded by the 5-seed rerun (section 5).
- An early "participant-balanced sampler" recommendation was reversed (it is a training choice, not a test of person-dependence).
- The skeleton's hidden-state collapse and dead weights were found only after the QLSTM code had been written; the all-qubit readout / `paper` cell was
  designed before that analysis.

## 9. Repository history (GitHub `1ouey/QLSTM`, public)
`c5f9af5` scaffold; `97ad241` classical baseline + tooling + first grid; `3eff91a` 5-seed rerun; `c71cb4a` optional CUDA support;
`9f6791a` handoff notes; this documentation commit follows.
