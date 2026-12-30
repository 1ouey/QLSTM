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
IBM hardware run (small classification-only run after the simulated noise study, decided 2026-12-26); barren-plateau analysis (gradient variance vs qubits).
General rule in the handout: compare with a classical baseline, a trivial (majority-class) baseline, and the model at
different sizes; "the delta is what matters, not the raw accuracy". The handout is silent about batch size, learning rate,
epochs, seeds, GPU/CPU, and the hidden size of the classical LSTM, so those choices are ours and must be justified in the report.

Scope decision: everything in the handout, including a small IBM hardware run (changed 2026-12-26).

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
| `configs/qlstm/` | `handout` and `improved` QLSTM (training settings provisional) |
| `configs/qlstm_design/`, `scripts/make_qlstm_design.py` | QLSTM design comparisons at 4 qubits |
| `configs/lstm_twins/`, `scripts/make_lstm_twins.py` | matched LSTM grid; run with `run_grid.py --dir lstm_twins` |
| `src/quantum/statevector.py` | exact batched simulator for any number of layers (re-uploading) |
| `src/quantum/formula.py` | exact closed form of the 1-layer circuit (optional) |
| `tests/test_qlstm.py` | 17 tests (handout equivalence, its weaknesses, the fixes, each fix removed, formula = PennyLane) |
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
- (All at lr 0.001; see 5.4 for the correction.) Sequence length: for hidden >= 8 T makes little difference; hidden 4 and 6 are worse at T=64. T=16 is also cheapest for the QLSTM
  (cost grows linearly with T). Why small models suffer at T=64 is untested (hypotheses: noisier averaged inputs, harder optimisation).
- Per-class recall, main row T16 h4 (rerun, mean over 5 seeds; walk/up/down/sit/stand/lay): 0.95 / 0.82 / 0.77 / 0.95 / 0.88 / 0.94.
  Main confusions (counts summed over 5 seeds): standing->sitting 195, downstairs->upstairs 203, upstairs->walking 166, laying->sitting 62.
  Upstairs recall is much lower at T64 h4 (0.39). The first grid had made upstairs look worse (0.62) at T16 h4 because of under-training.
- Per-person accuracy, main row: person 1 93.8%, 3 84.2%, 15 94.1%, 25 77.5%, 27 96.8% (person 25 is hardest). The validation mean depends on who is in the set.
- Whether PCA limits accuracy is untested. Evidence: all models at a given T share the same 4 features yet reach 93% with enough capacity, so
  the information is present; an early (old preprocessing order, single seed) run without PCA reached ~91% at hidden 4, but it is not reliable.

### 5.4 LSTM twins and learning rate (2026-12-25): 105 runs, `03_CODE/results/runs_lstm_twins/`, configs `configs/lstm_twins/`
Same protocol as 5.2 (batch 64, up to 300 epochs, patience 30, 5 seeds, validation only); new: features = hidden = n, hidden 2, lr 0.01.
F4 H4 at lr 0.001 is the 5.2 row. Accuracy in %, mean +- std (population std) over 5 seeds.

| LSTM | Params | T | lr 0.001 | lr 0.01 | Macro-F1 (0.01) | AUC (0.01) |
|---|---|---|---|---|---|---|
| F4 H4 | 190 | 16 | 88.9 +- 1.4 | **89.9 +- 0.9** | 89.5 | 0.988 |
| F4 H4 | 190 | 32 | 87.6 +- 3.5 | **91.0 +- 1.2** | 90.7 | 0.989 |
| F4 H4 | 190 | 64 | 80.6 +- 2.6 | **89.1 +- 2.1** | 89.0 | 0.985 |
| F6 H6 | 378 | 16 | 93.8 +- 1.5 | **95.4 +- 0.5** | 95.3 | 0.996 |
| F6 H6 | 378 | 32 | 91.7 +- 1.1 | **93.5 +- 1.6** | 93.4 | 0.993 |
| F6 H6 | 378 | 64 | 91.0 +- 2.1 | **93.4 +- 1.7** | 93.3 | 0.992 |
| F8 H8 | 630 | 16 | 93.2 +- 0.9 | **95.3 +- 1.2** | 95.1 | 0.996 |
| F8 H8 | 630 | 32 | 93.3 +- 1.1 | **96.2 +- 1.7** | 96.2 | 0.997 |
| F8 H8 | 630 | 64 | 93.7 +- 1.8 | **95.0 +- 1.5** | 95.0 | 0.995 |
| F4 H2 | 82 | 16 | 76.2 +- 5.6 | **81.7 +- 4.2** | 79.5 | 0.968 |
| F6 H2 | 98 | 16 | 84.8 +- 3.8 | **85.1 +- 1.8** | 84.1 | 0.978 |
| F8 H2 | 114 | 16 | 82.2 +- 8.6 | **88.3 +- 3.1** | 87.6 | 0.982 |

- lr 0.01 has the higher mean in all 12 comparisons and needs fewer epochs, so it is the LSTM setting from now on.
- Correction to 5.3: the weak T=64 result of hidden 4 was mostly the learning rate (80.6 -> 89.1).
- More PCA features help even at hidden 2 (81.7 -> 85.1 -> 88.3), so gains from 4 to 8 qubits cannot be credited to the qubits alone.
- Why two baselines: hidden = n matches the QLSTM's memory size, hidden 2 roughly matches its parameter count (68 / 96 / 124).
  Equal counts are not equal capacity: at n=4 the LSTM has 128 input/memory weights in its gates, the QLSTM none (angles only).

## 6. QLSTM implementation and analysis (code verified; trained so far: pilot 6.6 and 5-seed runs 6.8)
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
   16 RZ weights (of 32) have exactly zero gradient**; with 2 layers the first RZ layer becomes useful but
   the last one stays dead (12 of 16 weights live), because no rotation follows it. Same for `concat_linear` at 1 layer.
4. `sigmoid(<Z>)` limits gates to [0.27, 0.73] when no classical layer follows the circuit, so the forget gate cannot retain memory
   (0.73^16 ~ 0.006). Planned fix: `sigmoid(k * <Z>)`.
5. `RY(x)` then `RY(h)` on one qubit is `RY(x+h)`: in `paper` mode the circuit cannot tell input from memory.

### 6.3 Our own choices (untested): all-qubit readout (needed for a vector hidden state), weight init std 0.1, `concat_linear` structure
(common in QLSTM implementations; the original paper's exact structure should be re-checked before writing the report), features = hidden = qubits in the grid.

### 6.4 Only smoke-tested
One epoch of the 4-qubit `concat_linear` model (old preprocessing): 23% validation accuracy, ~34 s/epoch. Superseded by the pilot (6.6).

### 6.5 Handout and improved versions (2026-12-22, tested)
`handout` reproduces listing 6 (62 params with the linear head). `improved` (68 params) makes five changes, each a separate config option:
| Option | Handout | Improved | Weakness removed (tested) |
|---|---|---|---|
| `readout` | qubit0 | all | identical memory slots |
| `rot_order` | ry_rz | rz_ry | dead RZ weights (4 of 8 live -> 8 of 8, with all-qubit readout) |
| `memory_axis` | RY | RX | circuit sees only x + h |
| `gate_range` | fixed | learned | gates limited to 0.27-0.73; now sigmoid(k*<Z>+b), start k=3, b=1 (forget) or 0 (input, output); 6 params |
| `init_std` | 0.1 | 1.0 | RZ gradients ~50x weaker at 0.1 (scratch check: rms 0.0016 vs 0.089, RZ-RY order) |
Overall 8 of 8 weights per gate are live (1 of 8 in the handout) and all 4 features are used. Same circuit size: depth 7, 19 gates.
Effect on accuracy: see the pilot (6.6).

### 6.6 Pilot (2026-12-22): 100 epochs, batch 256, no early stopping, 1 seed (42), T=16, validation only; `03_CODE/results/pilot/`
| Model | Params | lr | Accuracy | Macro-F1 | AUC | Best epoch |
|---|---|---|---|---|---|---|
| handout | 62 | 0.001 | 42.8 | 0.302 | 0.818 | 100 |
| handout | 62 | 0.01 | 48.9 | 0.379 | 0.840 | 99 |
| improved | 68 | 0.001 | 69.8 | 0.683 | 0.927 | 100 |
| improved | 68 | 0.01 | **82.0** | 0.806 | 0.970 | 98 |
- First evidence that the QLSTM learns. The five changes add about 33 points at lr 0.01 (one seed: indicative only).
- Recall at lr 0.01 (walk/up/down/sit/stand/lay): handout 0.33/0/0/0.53/0.88/1.00; improved 0.83/0.72/0.56/0.88/0.88/0.98.
- lr 0.01 beats 0.001 for both models. Best epochs of 98-100 mean 100 epochs is too short.
- Not comparable yet with the LSTM's 88.9 (trained with batch 64, lr 0.001). Pilot times (37-42 min per run) are not usable: 4 parallel runs, busy laptop.

### 6.7 Closed form of the 1-layer circuit (verified against PennyLane)
Before the CNOT chain the qubits are independent; the chain turns Z_k into Z_0...Z_k, so `<Z_k> = s_0 * ... * s_k` with s_i the single-qubit
expectation before the chain. `src/quantum/formula.py` (option `simulator: formula`, default `pennylane`) gives the same outputs and gradients for all
our variants at 4 qubits and the same outputs at 6 and 8 (tests). One circuit call with weight gradients, batch 256 (scratch benchmark during the pilot):
4q 21.7 -> 0.81 ms, 6q 41.7 -> 0.79 ms, 8q 144 -> 0.81 ms. Full training: see 6.8.
Valid only for 1 layer without noise. Consequences for the report: disclose it; 1-layer models are cheap to compute classically, so no quantum advantage
can be claimed; give PennyLane training times, label formula times separately.

### 6.8 Improved QLSTM, 5 seeds, same settings as the LSTM of 5.2 (2026-12-22); `03_CODE/results/runs_qlstm/`
T=16, 4 qubits, batch 64, lr 0.001, up to 300 epochs, patience 30, `simulator: formula`, validation only.
| Model | Params | Accuracy | Macro-F1 | AUC |
|---|---|---|---|---|
| QLSTM improved | 68 | 76.6 +- 3.2 | 74.9 +- 3.4 | 0.955 |
| LSTM F4 H2 | 82 | 76.2 +- 5.6 | 72.7 +- 6.5 | 0.958 |
| LSTM F4 H4 | 190 | 88.9 +- 1.4 | 88.4 +- 1.6 | 0.985 |
- Per seed (42, 7, 123, 2024, 99): 73.7, 74.5, 78.3, 82.1, 74.2. Best epochs 118, 273, 296, 300, 296: 4 of 5 at the cap, so probably under-trained.
- Similar accuracy to the LSTM of similar size; about 12 points below the LSTM with the same hidden size.
- Recall (walk/up/down/sit/stand/lay): 0.78/0.60/0.45/0.89/0.87/0.91; downstairs is the weakest class.
- About 2.8 s/epoch with the formula (4 parallel runs) against ~42 s with PennyLane (single run, section 7).
- PennyLane check: the 5 trained models evaluated with `pennylane` and `formula` give identical predictions (0 of 1,801 differ, probabilities within 1.3e-6).

### 6.9 What each memory slot sees (verified for the CNOT patterns; the link to accuracy is a hypothesis)
With the chain 0-1, 1-2, 2-3, slot k gets s_0*...*s_k: slot 0 only ever uses feature 0, and long products shrink towards 0 (worse at 8 qubits).
With 1 layer any CNOT pattern gives products, never weighted sums. Order 2-3, 1-2, 0-1, 3-0 gives products of 2-3 values and lets every slot
receive all features within 3 time steps (one extra CNOT, no extra parameter). Alternative: a trainable linear layer W after each circuit
(replaces k and b, 142 params in total). Both are implemented (`entangler: ring`, `gate_range: linear`); results in 6.10.

### 6.10 Entanglement test, A (chain) against B (ring), lr 0.01 (2026-12-25); `results/runs_qlstm_design/`
T=16, 4 qubits, 68 params each, batch 64, up to 300 epochs, patience 30, same starting weights per seed, validation only.
| Model | Seeds 42 / 7 / 123 / 2024 / 99 | Accuracy | Macro-F1 | AUC |
|---|---|---|---|---|
| A (chain, = `improved`) | 77.5 / 75.7 / 86.5 / 86.6 / 68.7 | 79.0 +- 6.8 | 77.5 +- 7.4 | 0.960 |
| B (ring) | 75.4 / 75.3 / 75.1 / 76.9 / 79.0 | 76.3 +- 1.5 | 75.3 +- 1.6 | 0.959 |
| LSTM hidden 2 (82) | 86.7 / 78.7 / 76.2 / 86.6 / 80.2 | 81.7 +- 4.2 | 79.5 +- 5.8 | 0.968 |
| LSTM hidden 4 (190) | 90.2 / 90.3 / 89.4 / 91.2 / 88.6 | 89.9 +- 0.9 | 89.5 +- 1.1 | 0.988 |
- The ring did not help at 4 qubits: A is ahead on 4 of 5 seeds, but the 2.7-point difference is small against the seed spread. B is steadier. A stays the base design.
- lr 0.01 against 0.001 for A: 79.0 against 76.6 on average, better on 4 of 5 seeds (seed 99 stopped at epoch 40, best epoch 10).
- All runs stopped before epoch 170: more epochs are unlikely to help; training loss stays well above the LSTM's.
- Diagnosis (scratch analysis, seeds 42, 7, 123, 2024): same training accuracy (79.9 / 79.8), validation 81.6 / 75.7, so B generalises worse to new people
  (persons 15 and 25: -10 to -11 points; upstairs 70 -> 54, laying 94 -> 80). Accuracy lost when a feature is shuffled across recordings, features 0-3:
  A 44/13/22/9, B 35/14/30/6. Hypothesis, not proven: in A slot 0 sees feature 0 (strongest) alone, in B every slot is a product. Test: reversed order without the link, and old chain with the link.
- C and B + C (W layer) are not trained. If C is trained, it needs controls with the same W (142 params): no CNOTs, and tanh(a*x + b*h) instead of the circuit.

### 6.11 Angle encodings and data re-uploading (2026-12-25); `results/runs_qlstm_design/`
T=16, 4 qubits, hidden 4, lr 0.01, batch 64, up to 300 epochs, patience 30, 5 seeds, validation only.
| Version | Change on top of A | Params | Seeds 42 / 7 / 123 / 2024 / 99 | Accuracy | Macro-F1 | AUC |
|---|---|---|---|---|---|---|
| A | - | 68 | 77.5 / 75.7 / 86.5 / 86.6 / 68.7 | 79.0 +- 6.8 | 77.5 +- 7.4 | 0.960 |
| S | trainable angle scaling | 100 | 83.8 / 85.0 / 80.1 / 83.1 / 75.7 | 81.5 +- 3.3 | 80.5 +- 3.8 | 0.971 |
| T | arctan on x and h | 68 | 80.2 / 79.1 / 79.6 / 79.1 / 82.2 | 80.1 +- 1.1 | 79.1 +- 1.3 | 0.967 |
| ST | S + T | 100 | 85.2 / 81.5 / 73.8 / 72.2 / 79.9 | 78.5 +- 4.8 | 77.0 +- 6.4 | 0.960 |
| R | re-uploading, 2 layers | 100 | 79.1 / 84.2 / 77.1 / 80.2 / 79.6 | 80.0 +- 2.3 | 79.0 +- 2.2 | 0.963 |
| **RT** | R + T | 100 | 89.6 / 81.8 / 81.5 / 86.0 / 83.0 | **84.4 +- 3.1** | 83.8 +- 3.1 | 0.978 |
| LSTM hidden 2 | - | 82 | 86.7 / 78.7 / 76.2 / 86.6 / 80.2 | 81.7 +- 4.2 | 79.5 +- 5.8 | 0.968 |
| LSTM hidden 4 | - | 190 | 90.2 / 90.3 / 89.4 / 91.2 / 88.6 | 89.9 +- 0.9 | 89.5 +- 1.1 | 0.988 |

- **RT is the final design.** Rule fixed before the runs: adopt it only if it beats T (80.1) by more than 2 points. It does (+4.3, ahead on all 5 seeds).
- R and T alone add about 1 point to A; together 5.4. Mean training loss at the best epoch: A 0.52, T 0.45, R 0.44, RT 0.34, LSTM hidden 4 0.25.
- Against LSTM hidden 2: +2.7 points, ahead on 4 of 5 seeds, but 100 against 82 parameters: "at least comparable", not "better".
  Against LSTM hidden 4: -5.6 points, behind on all 5 seeds.
- Recall RT (walk/up/down/sit/stand/lay): 83/75/71/90/88/96; LSTM hidden 2: 87/59/60/93/90/93; LSTM hidden 4: 91/84/82/95/88/97.
- Circuit cost: RT 38 gates, depth 13 per circuit; 1-layer versions 19 gates, depth 7. Mean training time 18.6 min per run (4 parallel runs).
- Selection bias: RT is the best of 7 versions chosen on the same validation people; the test set gives the unbiased number.
- T (1 layer, 68 params) is the 1-layer version the handout asks for; report it next to RT.
- R and RT need more than the 1-layer formula: `src/quantum/statevector.py` (`simulator: statevector`) is an exact batched simulator, any number of layers,
  outputs and gradients checked against PennyLane at 4 qubits, outputs at 6 and 8.
- RT sizes for n = 4 / 6 / 8: 100 / 144 / 188 params and 38 / 58 / 78 gates per circuit (n = 6, 8 computed, not run yet).

### 6.12 Handout version, 5 seeds (2026-12-25): the "before" row; `results/runs_qlstm_design/qlstm_H_*`
Same settings as RT (T=16, 4 features, lr 0.01, batch 64, up to 300 epochs, patience 30, validation only).
| Model | Params | Seeds 42 / 7 / 123 / 2024 / 99 | Accuracy | Macro-F1 | AUC |
|---|---|---|---|---|---|
| Handout (H) | 62 | 51.5 / 51.7 / 50.9 / 51.2 / 50.5 | 51.2 +- 0.4 | 41.1 +- 1.2 | 0.842 |
| Final (RT) | 100 | 89.6 / 81.8 / 81.5 / 86.0 / 83.0 | 84.4 +- 3.1 | 83.8 +- 3.1 | 0.978 |
- Recall H (walk/up/down/sit/stand/lay): 51/4/0/43/88/99. All runs stopped early (best epochs 146-218), so it is limited by its design, not by training time.
- This replaces the 1-seed pilot number (48.9, batch 256, 100 epochs) in comparisons.

### 6.13 Final QLSTM at 16, 32 and 64 time steps (2026-12-25); `results/runs_qlstm_final/`
RT, 4 qubits, 100 params, lr 0.01, batch 64, up to 300 epochs, patience 30, validation only. LSTM hidden 4 has 190 params.
| Time steps | QLSTM RT, seeds 42 / 7 / 123 / 2024 / 99 | RT accuracy | RT macro-F1 | RT AUC | LSTM hidden 4 | Gap |
|---|---|---|---|---|---|---|
| 16 | 89.6 / 81.8 / 81.5 / 86.0 / 83.0 | **84.4 +- 3.1** | 83.8 +- 3.1 | 0.978 | 89.9 +- 0.9 | 5.6 |
| 32 | 77.5 / 80.2 / 83.5 / 81.7 / 82.0 | 81.0 +- 2.0 | 80.3 +- 1.9 | 0.969 | 91.0 +- 1.2 | 10.0 |
| 64 | 89.1 / 84.0 / 83.6 / 75.5 / 83.5 | 83.1 +- 4.4 | 82.5 +- 4.6 | 0.972 | 89.1 +- 2.1 | 6.0 |

- Longer sequences do not help RT. Paired differences: T=32 - T=16 = -3.4 (standard error 2.4), T=64 - T=16 = -1.3 (2.4): too close to rank. T=16 stays the main setting.
- The LSTM is ahead on all 5 seeds at every length.
- Mean training time per run (up to 4 in parallel): 18.6 / 21.0 / 42.2 min.

| Mean loss at the best epoch (train / validation) | T=16 | T=32 | T=64 |
|---|---|---|---|
| QLSTM RT | 0.34 / 0.44 | 0.44 / 0.52 | 0.36 / 0.47 |
| LSTM hidden 4 | 0.25 / 0.31 | 0.25 / 0.30 | 0.26 / 0.36 |

- Observed: RT underfits compared with the LSTM at every length. Not explained by sequence length alone (T=64 fits about as well as T=16).
- Observed: strong dependence on the starting weights. At T=64 the last-epochs training loss is 0.29 for seed 42 and 0.42 (flat) for seed 2024, with the same model.
- Observed: after the best epoch, validation loss rises for both models while training loss falls (overfitting to the 16 training people); early stopping limits it.
  Clear RT case: T=32 seed 42, train 0.48 -> 0.37, validation 0.57 -> 0.63.
- Observed: the three weakest runs have their best epoch at 13-16. The LSTM also peaks early (15-29 on many seeds) without a loss in accuracy, so early peaking is not the cause by itself.
- Possible causes, not tested: limited circuit outputs (fixed combinations of sines/cosines, values in [-1, 1]), hard optimisation landscape, small size (100 params),
  few training people, noisy model selection on 5 validation people. Possible checks: 6 and 8 qubits (size), gradient variance study (landscape), more seeds.

### 6.14 Final QLSTM with 4, 6 and 8 qubits, and size-matched LSTMs (2026-12-26)
T=16, lr 0.01, batch 64, up to 300 epochs, patience 30, 5 seeds, validation only. `results/runs_qlstm_final/`, `results/runs_lstm_twins/*_h3_*`.

| Qubits = features = hidden | Params | Seeds 42 / 7 / 123 / 2024 / 99 | Accuracy | Macro-F1 | AUC | Loss train / val | Gates, depth | Min per run |
|---|---|---|---|---|---|---|---|---|
| 4 | 100 | 89.6 / 81.8 / 81.5 / 86.0 / 83.0 | 84.4 +- 3.1 | 83.8 +- 3.1 | 0.978 | 0.34 / 0.44 | 38, 13 | 18.6 |
| 6 | 144 | 85.7 / 90.0 / 90.1 / 87.8 / 86.6 | **88.0 +- 1.8** | 87.4 +- 1.9 | 0.986 | 0.27 / 0.34 | 58, 15 | 31.1 |
| 8 | 188 | 85.2 / 88.8 / 88.0 / 91.4 / 88.0 | **88.3 +- 2.0** | 87.9 +- 2.1 | 0.985 | 0.24 / 0.35 | 78, 17 | 77.2 |

Accuracy against the LSTMs with the same features (parameters in brackets):

| Features | QLSTM RT | LSTM hidden 2 | LSTM hidden 3 (closest size) | LSTM, same hidden size |
|---|---|---|---|---|
| 4 | 84.4 +- 3.1 (100) | 81.7 +- 4.2 (82) | not run (132) | 89.9 +- 0.9 (190) |
| 6 | 88.0 +- 1.8 (144) | 85.1 +- 1.8 (98) | **91.7 +- 1.8 (156)** | 95.4 +- 0.5 (378) |
| 8 | 88.3 +- 2.0 (188) | 88.3 +- 3.1 (114) | **91.0 +- 1.2 (180)** | 95.3 +- 1.2 (630) |

- 4 -> 6 qubits: +3.6 (standard error of the paired difference 2.3, better on 4 of 5 seeds). 6 -> 8: +0.3 (1.0), no gain. 6 qubits is the best compromise.
- Features, memory and parameters grow with the qubits, so the gain cannot be credited to the qubits alone.
- **At almost equal size the LSTM is better:** hidden 3 is ahead of RT by 3.7 points at 6 features (all 5 seeds; standard error 1.4) and by 2.7 at 8 (4 of 5 seeds; 1.3).
  So the QLSTM does not use its parameters better than an LSTM. Do not claim an advantage in parameter efficiency.
- LSTM hidden 3 seeds: F=6 94.0 / 92.9 / 91.4 / 88.6 / 91.6 (macro-F1 91.4); F=8 91.4 / 91.0 / 89.5 / 90.2 / 92.9 (macro-F1 90.8).
- Underfitting falls with size (training loss 0.34 -> 0.27 -> 0.24); the validation loss stops improving from 6 to 8.
- Seed 42 is the only seed that does worse with more qubits; at 8 qubits it peaks at epoch 9 and then overfits.
- Simulator check: the 15 trained RT models at T=16 (4, 6, 8 qubits) give the same predictions in our simulator and in PennyLane (0 of 1,801 differ for each model; largest output difference 5e-5).
- Times come from up to 4 parallel runs with our simulator; measure each model alone, and also in PennyLane, for the final table.

### 6.15 6 and 8 qubits at 32 and 64 time steps (2026-12-26); `results/runs_qlstm_final/`, validation, 5 seeds
| Qubits (params) | T=16 | T=32 | T=64 |
|---|---|---|---|
| 4 (100) | 84.4 +- 3.1 | 81.0 +- 2.0 | 83.1 +- 4.4 |
| 6 (144) | 88.0 +- 1.8 | 87.5 +- 4.3 | 87.7 +- 2.9 |
| 8 (188) | 88.3 +- 2.0 | **91.6 +- 1.6** (F1 91.3) | 89.8 +- 1.5 |

Best QLSTM: 8 qubits, T=32. LSTM of the same size (hidden 3, 8 features, T=32, 180 params): 91.2 +- 3.2, so a tie; the LSTM with hidden 8 (630 params) gets 96.2.
LSTM hidden 3 with 4 features, T=16 (132 params): 87.8 +- 2.3, against 84.4 for the 4-qubit QLSTM (100 params).

### 6.16 Ablation of the final design (2026-12-26), T=16, 4 qubits; `results/runs_qlstm_ablation/` (5 seeds), `results/runs_qlstm_seeds/` (10 more)
| Version | 5 seeds | 15 seeds | Full minus this version, paired by seed (95% interval) |
|---|---|---|---|
| Full RT | 84.4 +- 3.1 | 84.9 +- 2.6 | |
| Readout of qubit 0 only | 66.4 +- 3.3 | - | 18.0 |
| Fixed gate range | 76.8 +- 4.1 | - | 7.6 |
| One layer (T) | 80.1 +- 1.1 | 79.8 +- 2.2 | +5.0 (2.6 to 7.5) |
| No arctan (R) | 80.0 +- 2.3 | 80.9 +- 2.6 | +4.0 (1.5 to 6.5) |
| RY before RZ | 81.4 +- 2.3 | 81.6 | +3.3 (1.4 to 5.2) |
| RY for the memory | 82.8 +- 3.7 | 83.8 | +1.0 (-1.3 to 3.3), not shown |
| Small start angles | 85.3 +- 0.3 | 84.8 | +0.1 (-2.0 to 2.2), no effect |
| 2 layers, data encoded once | 85.9 +- 1.5 | 85.6 +- 2.8 | -0.7 (-3.2 to 1.9), no effect |

- The gain of the second layer comes from the extra trained layer, not from re-uploading the data.
- Small start angles looked steadier with 5 seeds; this disappeared with 15.
- The design was chosen on the same validation people, so these gaps are "well supported", not proven.

### 6.17 QRNN (2026-12-26); `results/runs_qrnn/`, code `src/quantum/qrnn.py`, T=16, validation, 5 seeds
| Version | 4 qubits | 8 qubits |
|---|---|---|
| Handout (Project 11, listing 5) | 52.8 +- 5.8 (38 params) | 67.8 +- 2.7 (70) |
| Improved (one circuit of RT, no gates) | 70.8 +- 2.2 (46) | 72.4 +- 1.4 (86) |

Training and validation losses are nearly equal: it underfits. Two runs reached the 300-epoch limit.
The qubits are measured at every step, so the memory is classical (to be said in the report).

### 6.18 Circuit ideas and the original circuit (2026-12-26): code ready and tested, **not trained yet**
- `configs/qlstm_ideas/idea_n4_*` and `idea_n6_*`: 7 versions x 2 inner splits of the 16 training people x 3 seeds = 42 runs per size; the validation
  people are not used. Versions: reference, reading Z and X, strength per slot, final rotation, RZ(arctan x^2), and two combinations. See `IMPROVEMENTS.md`.
  Laptop: 4 qubits; second PC: 6 qubits (`SECOND_PC.md`). 8 qubits only for a winner.
  **Rule, fixed before any result** (`scripts/compare_ideas.py`): at least 2 points on both splits with 4 qubits AND at least 2 points on average with 6 qubits;
  then confirmation on the usual split with new seeds.
- Two features per qubit is a separate optional experiment (`two_features_T16_n4`): 6 and 8 qubits would need 12 and 16 features, only 9 signals exist.
- **Results of the screening** (mean gain over the reference on split 0 / split 1; reference 77.1 / 81.4 with 4 qubits, 81.5 / 78.6 with 6):

  | Version | 4 qubits | 6 qubits | Rule |
  |---|---|---|---|
  | final rotation | +5.7 / +2.3 | +5.5 / +2.6 | **passes, the only one** |
  | Z and X + strength per slot | +7.0 / +1.8 | +4.1 / +3.4 | misses by 0.2 |
  | Z and X | +5.0 / +0.6 | +5.6 / +4.1 | no |
  | strength per slot + final rotation | +2.0 / +1.4 | +5.0 / +4.0 | no |
  | strength per slot | +1.7 / +1.7 | +2.2 / +2.7 | no |
  | RZ(arctan x^2) | +1.0 / -1.1 | +2.3 / +1.3 | no |

- **Night of 27 December** (`scripts/make_qlstm_rtf.py`; RTF = RT + final rotation, 132 / 192 / 252 params for 4 / 6 / 8 qubits). Confirmation on the usual split,
  T=16, 4 qubits, seeds 101-110: RTF, and also the runner-up although it missed the rule (best average gain; to be said in the report).
  Decision fixed before the results: a version needs a mean gain of at least 2 points over RT with the same seeds; if both have it, the runner-up (174 params)
  is taken only if it beats RTF by at least 2 points. Started at the same time, before the confirmation is known: RTF with 8 qubits (T=16, 32; laptop),
  6 qubits (T=16, 32) and 4 qubits (T=32, 64) (second PC), and LSTMs of the same size (6 or 8 features, hidden 4: 222 / 254 params).
- `chen_T16_f4_h4`: circuit of the original QLSTM paper (`src/quantum/chen.py`, 8 qubits, 6 circuits, 270 params), 5 seeds.
- `configs/qrnn_ablation/`: improved QRNN minus one change at a time (7 versions x 5 seeds = 35 runs). On hold: the improved QRNN should use the final QLSTM circuit.
- Outputs and gradients checked against PennyLane (`tests/test_ideas.py`; outputs only for the original circuit).

### 6.19 Confirmation of the circuit ideas and original circuit (night of 27 December), validation
T=16, 4 qubits, seeds 101-110: RT 85.2 +- 2.3; RTF (RT + final rotation) 86.8 +- 1.8, gain +1.7 (95% interval -0.3 to 3.6); Z and X + strength per slot 86.2 +- 3.9,
gain +1.0 (-2.2 to 4.2). **Neither reaches the 2 points fixed beforehand.** The gains of the screening (+4.0, +4.4) shrank.

| Qubits, T (5 seeds) | RT | RTF | Difference |
|---|---|---|---|
| 4, 32 | 81.0 +- 2.0 | 84.4 +- 3.5 | +3.4 |
| 4, 64 | 83.1 +- 4.4 | 87.6 +- 3.6 | +4.5 |
| 6, 16 | 88.0 +- 1.8 | 90.8 +- 1.6 | +2.8 |
| 6, 32 | 87.5 +- 4.3 | **91.8 +- 1.5** | +4.3 |
| 8, 16 | 88.3 +- 2.0 | 89.1 +- 1.9 | +0.8 |
| 8, 32 | **91.6 +- 1.6** | 89.1 +- 1.8 | -2.5 (worse with all 5 seeds) |

- RTF makes the last slots stronger (spread of the candidate, last slot: 0.09 -> 0.20 with 6 qubits, 0.10 -> 0.17 with 8, T=32), but with 8 qubits and T=32 it overfits:
  lower training loss, higher validation loss, best epoch 24 instead of 104 on average.
- LSTMs of similar size (hidden 4): 6 features (222 params) 94.1 / 94.5, 8 features (254) 95.0 / 93.8 at T = 16 / 32. So a tie at about 180 params, the LSTM is better above.
- Original QLSTM circuit (`chen_T16_f4_h4`, 270 params, 5 seeds): 75.3 +- 5.1, against 84.4 +- 3.1 for RT (100 params) with the same seeds and training settings (not tuned for it).
- New design proposed by the user: only the changes that helped, i.e. RTF without re-uploading; `final_init: zero` starts the final rotation at angle 0. Results: 6.21.

### 6.20 Classical swap: is the quantum part useful? `results/runs_swap/`, code `src/quantum/swap.py`, validation
Each circuit of RT replaced by a small classical block, y_i = tanh(a_i x'_i + b_i h'_i + d_i y_(i-1) + e_i); everything else and the training settings unchanged.

| Size | RT (quantum) | Classical block | Difference (95% interval) | Seeds won |
|---|---|---|---|---|
| 4 qubits, T=16, 15 seeds | 84.9 +- 2.6 (100 params) | 81.8 +- 4.4 (96) | +3.1 (+0.8 to +5.5) | 13 / 15 |
| 8 qubits, T=32, 5 seeds | 91.6 +- 1.6 (188) | 86.9 +- 1.5 (184) | +4.7 (+1.0 to +8.4) | 5 / 5 |

Limits: this is not a quantum advantage. Only one kind of classical block was tried, the circuit was tuned and the block was not, and the test used RT, not the new design.

### 6.21 Extra turn combinations, 4 qubits, T=16; `results/runs_qlstm_combos/`, seeds 101-110, validation
Differences against RT with the same seeds.

| Version | Params | Accuracy | Difference to RT (95% interval) | Seeds won |
|---|---|---|---|---|
| **Extra turn (random start), no re-uploading** (`once_final`) | 132 | **88.5 +- 2.0** | +3.4 (+1.3 to +5.4) | 10 / 10 |
| Extra turn (start at 0), no re-uploading (`once_final_zero`) | 132 | 88.3 +- 2.3 | +3.1 (+0.8 to +5.5) | 9 / 10 |
| Same, also reading X (`once_final_zero_zx`) | 156 | 88.1 +- 1.7 | +2.9 (+1.6 to +4.3) | 9 / 10 |
| Extra turn (start at 0), with re-uploading (`reupload_final_zero`) | 132 | 87.3 +- 1.3 | +2.1 (-0.1 to +4.3) | 7 / 10 |
| RTF: extra turn (random start), with re-uploading | 132 | 86.8 +- 1.8 | +1.7 (-0.3 to +3.6) | 7 / 10 |
| RT | 100 | 85.2 +- 2.3 | | |

- Without the extra turn (RT without re-uploading): 85.4 +- 3.3. Reading X adds nothing. The first three rows cannot be ranked.
- Several versions were compared on the same validation people, so the gain of the best one may be a little optimistic.
- An LSTM with the same number of weights (hidden 3, 132) reaches 87.8 at this size: a tie.
- 8 qubits, T=32 and the other sizes: 6.22.

### 6.22 New design at every size, **frozen** (28 December); `runs_qlstm_new/`, `runs_qlstm_sizes/`, `runs_qlstm_combos/`, validation
**Frozen QLSTM = RT + extra turn (`final_rotation`, random start), without re-uploading.** 5 seeds (4 qubits, T=16: 10 seeds). RT in brackets.

| Qubits (params) | T=16 | T=32 | T=64 |
|---|---|---|---|
| 4 (132) | 88.5 +- 2.0 (85.2) | 87.7 +- 2.1 (81.0) | 86.9 +- 2.2 (83.1) |
| 6 (192) | **92.9 +- 0.9** (88.0) | 91.1 +- 0.6 (87.5) | 91.7 +- 2.8 (87.7) |
| 8 (252) | 92.3 +- 1.6 (88.3) | 91.6 +- 1.0 (91.6) | to run (89.8) |

- Better than RT at 7 of 8 sizes, equal at the other one (average +3.8). Best: 6 qubits, T=16.
- 8 qubits, T=32, extra turn starting at 0: 92.4 +- 0.7, against 91.6 +- 1.0 at random: +0.8 (-1.2 to +2.7), not clear, and 88.3 against 88.5 with 4 qubits.
  The random start is kept: simpler, like all other angles. Both beat RTF (with re-uploading, 89.1) with all 5 seeds.
- Overfitting with 8 qubits, T=32: validation minus training loss over the last 10 epochs 0.18, against 0.26 for RTF and 0.09 for RT.
- LSTMs of similar size (T = 16 / 32 / 64). F4 H3 (132): 87.8 / 86.1 / 85.3. F6 H3 (156): 91.7 / 91.3 / 90.8. F6 H4 (222): 94.1 / 94.5 / 93.6. F8 H4 (254): 95.0 / 93.8 / 93.7.
  So the QLSTM equals an LSTM of the same size with 4 qubits, and the LSTM is 2 to 3 points better with 8.

### 6.23 Classical swap at every size; `results/runs_swap/`, validation
Classical block (96 / 140 / 184 params) against RT (100 / 144 / 188) and the frozen design (132 / 192 / 252). 5 seeds (block, 4 qubits, T=16: 15). 95% intervals paired by seed.

| Qubits, T | Block | RT minus block | Frozen design minus block |
|---|---|---|---|
| 4, 16 | 81.8 +- 4.4 | +3.1 (+0.8 to +5.5), 15 seeds | +6.1 (+2.9 to +9.3), 10 seeds |
| 6, 16 | 90.1 +- 1.0 | -2.1 (-4.5 to +0.3) | +2.8 (+1.3 to +4.2) |
| 8, 16 | 90.8 +- 2.0 | -2.5 (-6.6 to +1.6) | +1.5 (-1.1 to +4.1) |
| 4, 32 | 78.8 +- 2.7 | +2.2 (-1.4 to +5.8) | +8.9 (+3.9 to +14.0) |
| 6, 32 | 86.5 +- 1.1 | +1.0 (-4.6 to +6.5) | +4.6 (+2.9 to +6.3) |
| 8, 32 | 86.9 +- 1.5 | +4.7 (+1.0 to +8.4) | +4.7 (+2.7 to +6.7) |
| 4, 64 | 78.0 +- 8.4 | +5.2 (-11.4 to +21.7) | +9.0 (-5.0 to +23.0) |
| 6, 64 | 83.7 +- 5.0 | +4.0 (-0.3 to +8.3) | +8.0 (+0.6 to +15.4) |
| 8, 64 | 84.8 +- 3.9 | +5.0 (+0.7 to +9.3) | to run |

RT, with the same number of params as the block, is behind it with 6 and 8 qubits at T=16 (not clear). The frozen design is ahead at all 8 sizes, but it has about 37% more params.

### 6.24 QRNN with the frozen circuit, and its ablation; `results/runs_qrnn/qrnn_new_*`, `results/runs_qrnn_new_ablation/`, T=16, 5 seeds, validation
4 qubits: **78.2 +- 0.7** (54 params; older circuit 70.8). 8 qubits: **82.1 +- 2.1** (102; older 72.4). Better with all seeds.
Changes from the 4-qubit version: qubit 0 only -15.0; RY for memory -8.9; re-uploading back -6.3; no extra turn -5.4; one layer -4.9; no arctan -4.2;
RY before RZ -1.4 (not clear); small start angles +0.6 (not clear). It supports the frozen circuit: the extra turn helps, re-uploading hurts.

### 6.25 Classical RNN of about the QRNN's size; `results/runs_rnn_twins/`, `src/classical/rnn.py`, T=16, 5 seeds, validation
4 features: RNN hidden 3 (51 params) 69.5 +- 5.5, QRNN 78.2 +- 0.7 (54): QRNN +8.7 (+1.1 to +16.4), 5 of 5 seeds.
8 features: RNN hidden 5 (111 params) 86.8 +- 4.5, QRNN 82.1 +- 2.1 (102): QRNN -4.8 (-9.1 to -0.4), 1 of 5 seeds.
The circuit helps the very small model only.

### 6.26 QRNN (frozen circuit) at the other sizes; `results/runs_qrnn/qrnn_new_*`, 5 seeds, validation

| Qubits (params) | T=16 | T=32 | T=64 |
|---|---|---|---|
| 4 (54) | 78.2 +- 0.7 | 73.0 +- 1.7 | 69.2 +- 0.4 |
| 6 (78) | 78.8 +- 4.4 | 74.2 +- 1.1 | 70.4 +- 3.2 |
| 8 (102) | 82.1 +- 2.1 | 78.8 +- 1.4 | 74.3 +- 1.3 |

- With 4 qubits the QRNN loses about 9 points from T=16 to T=64, the frozen QLSTM less than 2 (88.5 / 87.7 / 86.9). The QLSTM is also bigger (132 params),
  so the gates are not shown to be the only cause. T changes the pooling of the same 2.56 s window: a larger T is a finer sampling, not a longer recording.
- With 6 qubits: T=64 minus T=16 = -8.4 (-15.2 to -1.6, 5 of 5 seeds lower); T=32 minus T=16 = -4.6 (-9.6 to +0.4, 4 of 5 lower). At T=64, 6 qubits minus 4 qubits = +1.2 (-3.0 to +5.3):
  not clear. The frozen QLSTM with 6 qubits keeps 92.9 / 91.1 / 91.7.
- With 8 qubits: T=64 minus T=16 = -7.7 (-12.2 to -3.3, 5 of 5 seeds lower); T=32 minus T=16 = -3.3 (-5.1 to -1.5, 5 of 5 lower). 8 qubits are the best QRNN at every T
  (T=32: +4.6 over 6 qubits, +1.6 to +7.5; T=64: +4.0, -0.1 to +8.0), but the drop with T stays. QLSTM minus QRNN, 8 qubits, T=32: +12.8 (+11.3 to +14.3).
- QRNN with 8 qubits minus the classical RNN of its size (F8 H5): -3.9 (-9.4 to +1.6) at T=32, -2.2 (-6.0 to +1.5) at T=64: no advantage.
- T=64 was trained on a cloud computer (Python 3.13, torch 2.15.0+cu132 on CPU, same package versions; `REMOTE_JOB.md`). For each run the config was compared
  with ours and the validation accuracy recomputed from the returned weights: identical. Its training times are not used.

### 6.27 Do models without gates lose accuracy with more time steps? `results/runs_rnn_twins/`, 5 seeds, validation

| Model (params) | T=16 | T=32 | T=64 | T=64 minus T=16 (95% interval, paired by seed) |
|---|---|---|---|---|
| QRNN, 4 qubits (54) | 78.2 +- 0.7 | 73.0 +- 1.7 | 69.2 +- 0.4 | -9.0 (-9.7 to -8.3) |
| RNN, F4 H3 (51) | 69.5 +- 5.5 | 67.4 +- 2.4 | 66.5 +- 1.4 | -3.0 (-9.9 to +4.0) |
| RNN, F8 H5 (111) | 86.8 +- 4.5 | 82.7 +- 3.3 | 76.5 +- 3.2 | -10.3 (-15.5 to -5.0) |
| QLSTM, 4 qubits (132) | 88.5 +- 2.0 | 87.7 +- 2.1 | 86.9 +- 2.2 | -1.6 (different seeds at T=16) |
| LSTM, F4 H3 (132) | 87.8 +- 2.3 | 86.1 +- 3.6 | 85.3 +- 2.2 | -2.5 |

- The larger RNN, nearly the size of the QLSTM, drops like the QRNN; both gated models keep their accuracy. This suggests that the missing gates cause the drop, not the
  quantum circuit. One dataset only, and a larger T is a finer sampling of the same 2.56 s, not a longer recording. The small RNN starts low, so it has less to lose.
- QRNN minus the RNN of its size (51 params): +8.7 (+1.1 to +16.4), +5.6 (+1.8 to +9.4), +2.7 (+0.5 to +4.9) at T = 16, 32, 64; 5 of 5 seeds each time.
- A trainable k and b in the QRNN, h = tanh(k <Z> + b), is coded and tested (`memory_range: learned`, `configs/qrnn_kb/`) but was **not trained** (user decision): in the QLSTM
  k and b belong to the gates, and its memory circuit has none either. QLSTM = this circuit + gates + cell state, QRNN = this circuit alone.

### 6.28 Barren plateaus of the frozen gate circuit; `scripts/barren_plateaus.py`, `results/analysis/`, no training
Variance of the gradient of <Z_j> with respect to the first RY weight of qubit 0, over 500 random circuits per size (n = 2 to 10, L = 1, 2, 4, 8). Our case: 2 layers, normal start with std 1.

| Read qubit | n=2 | n=4 | n=6 | n=8 | n=10 | Factor per added qubit (95% bootstrap) |
|---|---|---|---|---|---|---|
| first | 0.173 | 0.151 | 0.152 | 0.149 | 0.168 | 1.00 (0.98 to 1.01) |
| middle | 0.173 | 0.022 | 0.029 | 0.007 | 0.007 | 0.68 (0.65 to 0.71) |
| last | 0.082 | 0.016 | 0.0039 | 0.0009 | 0.0002 | 0.48 (0.46 to 0.50) |

- The CNOT chain makes qubit 0 a local readout (no plateau at 1 or 2 layers) and the last qubit a global one (variance halves with each qubit), as in Cerezo et al. 2021.
- More layers also flatten the first qubit: at n=10, 0.23 / 0.17 / 0.07 / 0.015 for 1 / 2 / 4 / 8 layers. The uniform start of McClean et al. gives the same picture.
- This weight is the farthest from the last qubit, so it is the worst case. Mean variance over all weights, last qubit, 2 layers: 0.097 (n=2) to 0.0024 (n=10), a slower decay.
- With 4 to 8 qubits it does not prevent training; the trend shows what to expect with more qubits. Up to 10 qubits a fit cannot prove an exponential law.
- One gate circuit only. The loss of accuracy of the QRNN with T is another effect (memory over time), not a barren plateau.
- Gradients checked against PennyLane and the parameter-shift rule (`tests/test_barren.py`).

### 6.29 Gradient of the loss in the complete final QLSTM and QRNN; `scripts/loss_gradients.py`, `results/analysis/loss_gradients*`, no training
**Barren plateau.** 200 random starts per size, 64 training windows each. Variance between starts of the loss gradient, mean over all circuit weights, T=16 (x 1e-4):

| Model | n=2 | n=4 | n=6 | n=8 | Factor per added qubit, T=16 / 32 / 64 |
|---|---|---|---|---|---|
| QLSTM | 8.0 | 2.2 | 1.1 | 0.7 | 0.67 / 0.60 / 0.66 |
| QRNN | 33 | 6.1 | 3.0 | 1.8 | 0.62 / 0.61 / 0.61 |

Both models lose about 35 to 40% of the variance per added qubit (n also changes the features and the hidden size); T has little effect. The QRNN gradient is the larger one,
so a barren plateau does not explain why the QRNN is less accurate.

**Through time.** Size of dL/dx_t divided by its value at the last step (median over the trained models, 512 training windows):

| Trained model | T=16, first step | T=32, first step | T=64, first step | Steps above 0.1, T=16 / 32 / 64 |
|---|---|---|---|---|
| QLSTM, 4 qubits | 0.70 | 0.41 | 0.71 | 16 / 32 / 64 (all) |
| QLSTM, 6 qubits | 0.87 | 0.59 | 0.30 | 16 / 32 / 64 (all) |
| QLSTM, 8 qubits | 0.76 | 0.40 | 0.20 | 16 / 32 / 64 (all) |
| QRNN, 4 qubits | 0.015 | 0.001 | 2e-6 | 5 / 5 / 5 |
| QRNN, 6 qubits | 0.004 | 5e-5 | 3e-6 | 4 / 4 / 5 |
| QRNN, 8 qubits | 0.011 | 0.005 | 2e-7 | 4 / 4 / 3 |

- The trained QRNN uses only its last 3 to 5 steps, whatever T is. These cover about 0.5 to 0.8 s of the 2.56 s window at T=16 and 0.1 to 0.2 s at T=64: this fits its loss of accuracy with T (6.26, 6.27).
- The trained QLSTM uses every step (median over the models; exception: with 8 qubits and T=64, seed 123 alone keeps 28 of 64 steps above 0.1, first step 0.04). At a random start it already forgets much less (T=64, first step, 4 qubits: 3e-4 against 6e-21).
- This is a vanishing gradient through time, not a barren plateau. It supports the role of the gates and the cell state but does not separate them.
- The gradient is a local measure of influence. Checked against finite differences (`tests/test_barren.py`).

### 6.30 Trained QLSTM on a real quantum computer (IBM Kingston, 29 December); `03_CODE/ibm/`, `results/ibm/`
**Setup.** Frozen QLSTM, 4 qubits, T=16, seed 103: the seed closest to the mean accuracy (88.45 against 88.52), not the best. 20 validation recordings, drawn with a fixed random seed, six classes
in turn; test people not used. The four gate circuits run side by side on 4 separate lines of 4 qubits (16 qubits, 24 CZ, depth 32), 1,024 shots, dynamical decoupling, reading errors
corrected from |0...0> and |1...1> measured in every job. Open Plan, 258 of the 600 free seconds used. A = every step alone, memory from the exact simulator (1 job, 90 s);
B = whole recording, memory from the computer (16 jobs in a row, 144 s).

| | Same class as the exact simulator | Error of <Z>, raw / corrected (A) | Memory error at the last 4 steps, A / B |
|---|---|---|---|
| IBM Kingston | 20 of 20 (A and B) | 0.037 / 0.035 | 0.060 / 0.076 |
| Simulated noise (Fez) | 20 of 20 (A and B) | 0.026 / 0.025 | 0.031 / 0.039 |
| Random shots only | 20 of 20 (A and B) | 0.024 / 0.024 | 0.031 / 0.039 |

- Right: 17 of 20 everywhere, the same as the exact simulator. 20 recordings are too few for an accuracy: the result is the agreement with the simulator.
- In B the memory error grows for about 8 steps, then stays near 0.075: the errors do not explode over 16 steps.
- The measured values shrink by about 6% (slope 0.94; 0.98 in the simulated noise). The noise model misses about a third of the real error. Reading errors: 0.3 to 0.4% (0 read as 1), 1.0% (1 read as 0).
- First small test (2 recordings, 12 s): qubit 147 read 1 as 0 in 10.6% of the cases (calibration: 0.5% readout error), error of <Z> 0.22 on that qubit. It was excluded **before** the main run,
  for its reading error and not for the answers of the model; second small test (12 s) passed. Both are kept in `results/ibm`.
- Rehearsed on a noisy simulator first; the circuit equals our simulator to 3e-7 (`ibm/run_ibm.py check`).

### 6.31 Training time and circuit size of the final models; `scripts/cost.py`, `results/analysis/cost.csv`
Seconds per training epoch (87 batches of 64), 1 CPU thread, each model alone on the laptop (a browser was open), T = 16 / 32 / 64:

| Model | 4 qubits (F=4) | 6 qubits (F=6) | 8 qubits (F=8) |
|---|---|---|---|
| LSTM of similar size | 0.08 / 0.10 / 0.16 | 0.09 / 0.11 / 0.17 | 0.09 / 0.11 / 0.17 |
| QRNN | 4.8 / 9.9 / 20.8 | 7.4 / 15.2 / 31.7 | 12.7 / 26.9 / 78.4 |
| QLSTM | 7.0 / 14.2 / 28.6 | 14.5 / 29.8 / 60.8 | 33.4 / 67.5 / 130.3 |

One gate circuit: depth 13 / 15 / 17 and 6 / 10 / 14 CNOTs for 4 / 6 / 8 qubits; translated for an IBM Heron: depth 25 / 33 / 41, no extra two-qubit gates. Circuits per window: 4T (QLSTM), T (QRNN).

### 6.32 Simulated noise, QLSTM and QRNN with 4, 6 and 8 qubits, T=16; `scripts/noise_study.py`, `results/analysis/noise.csv`, no training
All trained seeds (4-qubit QLSTM 10, others 5), all 1,801 validation windows, mean accuracy. r = average error rate of a CNOT (single-qubit gates r/10), e = probability to read a bit wrong. No correction.

| Setting | QLSTM 4 | QLSTM 6 | QLSTM 8 | QRNN 4 | QRNN 6 | QRNN 8 |
|---|---|---|---|---|---|---|
| no noise | 88.5 | 92.9 | 92.3 | 78.2 | 78.8 | 82.1 |
| r = 0.5% | 88.5 | 92.9 | 92.2 | 78.1 | 78.6 | 81.4 |
| r = 1% | 88.5 | 92.5 | 92.0 | 77.6 | 77.4 | 80.0 |
| r = 2% | 87.7 | 91.6 | 90.7 | 73.8 | 72.1 | 75.3 |
| r = 5% | 81.9 | 83.2 | 79.3 | 43.3 | 37.2 | 39.9 |
| e = 5% | 88.4 | 92.4 | 92.2 | 76.9 | 76.7 | 80.0 |
| 128 shots | 82.7 | 89.6 | 89.1 | 70.7 | 71.1 | 74.1 |
| 1,024 shots | 87.8 | 92.6 | 91.8 | 76.9 | 77.3 | 81.4 |
| mix near IBM Kingston (r = 0.2%, e = 0.7%, 1,024 shots) | 87.7 | 92.1 | 92.0 | 76.7 | 76.9 | 80.8 |

- At the error rates of a present IBM computer (mix) every model loses 0.3 to 1.9 points, and 6 and 8 qubits stay ahead of 4: at this level the noise does not cancel the gain of more qubits.
- More qubits do suffer more from gate errors: at r = 5% the QLSTM loses 6.6 / 9.7 / 13.0 points with 4 / 6 / 8 qubits, and 4 qubits pass 8 (81.9 against 79.3).
- The QRNN is more fragile than the QLSTM: r = 5% costs it 35 to 42 points, 128 shots 7 to 8 (QLSTM 3 to 6). Its memory is the raw measured value; the QLSTM passes it through gates and a cell state.
- Reading errors matter least; the number of shots matters most at realistic settings.
- Link with the real run (6.30): the measured values of IBM Kingston shrink by 6% (slope 0.939). The same shrinking needs r of about 1.0% in this model, 5 times the calibrated 0.2%:
  the real computer behaves like the r = 1% row, where the QLSTM still loses less than 0.5 points (plus the effect of the shots).
- Limits: depolarising noise only, no crosstalk, no drift. The real computer (6.30) was noisier than its calibration.
- Checked against PennyLane `default.mixed`; without noise the known accuracies come out exactly (`tests/test_noise.py`).

### 6.33 IBM Kingston with 4, 6 and 8 qubits (29 December); `ibm/compare_sizes.py`, `results/ibm/ibm_sizes.csv`
Same 20 validation recordings, T=16, whole recording on the computer (part B, 16 jobs, 1,024 shots). For each size, the trained seed closest to the mean accuracy (seeds 103, 7, 2024).

| Qubits per circuit (used in total) | CNOTs per circuit | Same class as the exact simulator | Right (exact simulator) | Error of <Z>, corrected | Slope | r giving the same shrinking | Memory error, last 4 steps |
|---|---|---|---|---|---|---|---|
| 4 (16) | 6 | 20 of 20 | 17 (17) | 0.035 | 0.94 | 1.1% | 0.076 |
| 6 (24) | 10 | 18 of 20 | 15 (17) | 0.031 | 0.95 | 0.7% | 0.060 |
| 8 (32) | 14 | 19 of 20 | 16 (17) | 0.033 | 0.95 | 0.7% | 0.055 |

- 57 of 60 answers unchanged. The error per measured value is about the same at the three sizes: no visible cost of more qubits up to 8.
- 20 / 18 / 19 are too close to rank the sizes (20 recordings, other qubits of the computer and another model for each size).
- Changed answers: 6 qubits, recordings 9 (downstairs -> upstairs) and 18 (laying -> sitting); 8 qubits, recording 20 (upstairs -> walking). Recordings 9 and 20 were close calls without noise
  (margin 0.81 and 0.57 between the two best scores, among the 2 smallest of the 20); recording 18 was not (margin 2.31).
- 200 simulations with the fitted r and 1,024 shots expect 19 to 20 unchanged answers at every size. The 18 with 6 qubits is below: the real computer has errors that simple depolarising noise does not describe.
- Bad qubit: the first try with 6 qubits stopped after one step by an automatic check fixed before the run (error above 0.1 on a qubit or reading errors above 5%): qubit 106, error 0.124.
  It was excluded like 147; the data of that step are kept.
- Free time: 555 of 600 seconds used in total, 45 left. Rehearsed before: 20 of 20 for both sizes with simulated noise and with random shots only.

### 6.34 FINAL TEST (9 test people, once), `results/final_test/`
135 models trained on the 21 other people (`scripts/final_train.py`), tested once with `scripts/final_test.py`; statistics: `scripts/final_stats.py` (reads the saved probabilities).
Accuracy in %, mean +- sd over 5 seeds. Main table: T=16. Majority class 18.2.

| Model | T=16 | T=32 | T=64 |
|---|---|---|---|
| QLSTM, n=4 | 80.9 +- 1.7 | 83.2 +- 1.8 | 79.8 +- 2.1 |
| QLSTM, n=6 | 85.8 +- 0.9 | 85.6 +- 1.5 | 85.0 +- 1.2 |
| QLSTM, n=8 | 86.8 +- 1.0 | 87.4 +- 1.5 | 86.9 +- 1.5 |
| LSTM, n=4 | 82.4 +- 1.9 | 80.5 +- 2.3 | 78.4 +- 1.0 |
| LSTM, n=6 | 88.1 +- 0.8 | 87.8 +- 0.8 | 86.8 +- 1.5 |
| LSTM, n=8 | 88.2 +- 0.7 | 88.2 +- 0.8 | 87.1 +- 1.3 |
| QRNN, n=4 | 69.5 +- 0.6 | 67.5 +- 1.3 | 65.6 +- 1.5 |
| QRNN, n=6 | 72.3 +- 1.5 | 69.0 +- 0.4 | 66.2 +- 0.7 |
| QRNN, n=8 | 74.9 +- 2.3 | 71.8 +- 2.0 | 70.0 +- 1.1 |

- QLSTM minus LSTM at T=16: -1.5 / -2.3 / -1.4 points (n=4/6/8); between people: -2.8 to -0.2, -5.1 to 0.5, -3.0 to 0.2. After Holm over the 9 sizes only n=6, T=32 is clear (between people, -2.2, p 0.006). No advantage of the QLSTM.
- QLSTM minus QRNN: +11.4 to +18.9 points, clear at all 9 sizes, better for 9 of 9 people every time.
- T=64 minus T=16: QRNN -3.9 / -6.1 / -4.9 (clear), QLSTM -1.1 / -0.8 / +0.1 (not clear), LSTM -4.0 (clear with n=4) / -1.3 / -1.1.
- Every model is about 4 to 9 points lower than on the validation people. Person 10 is the hardest for all models (50 to 66% at T=16); best and worst person differ by 32 to 43 points.
- Known limit: the classical block, the classical RNN and the 156-weight LSTM were not in the final plan (validation only; user decision, 29 December).
- An earlier classical project (`python/QLSTM_project`, another LSTM on 9 signals x 128 steps) already scored the test people (91.9% and 90.1 +- 1.0%). No sign that it influenced the QLSTM or QRNN; to be said in the report.

### 6.35 Checks after the external review of the report (no training); `scripts/extra_checks.py`, `review_check/`
- **Influence of the time steps in the classical models** (`results/analysis/influence_classical.csv`, method of 6.29), steps above 0.1 at T=16 / 32 / 64: LSTM 16/32/64, 16/32/64, 16/32/49 (4, 6, 8 features);
  RNN 16/6/9 (4 features), 16/10/13 (8). Same contrast as QLSTM and QRNN: the two models without gates forget. The QRNN forgets faster (3 to 5 steps).
- **Noise at the level fitted on the real run** (`noise_fitted.csv`; CNOT 1%, readout 0.7%, 1,024 shots), points lost with 4/6/8 qubits: QLSTM 1.2/0.9/0.9, QRNN 3.6/3.8/3.2.
- Corrections: QRNN minus RNN with 8 features is not clear with Welch (-4.8, -10.9 to 1.4; the -9.1 to -0.4 of 6.27 pairs the seeds of two different models); 1,024 shots explain about half of the squared error on IBM (42/56/52%);
  output j of the circuit depends on inputs up to j+2, the classical block only up to j; without PyTorch's second bias the LSTMs have 120/144/206/238 weights.

### 6.36 Second review, text only (`review_check/check_second_review.py`)
- **Exploratory, added after the final test:** QLSTM minus LSTM per person, averaged over n = 4, 6, 8: T=16 -1.7 points (-2.6 to -0.8), lower for 9 of 9 people; T=32 -0.1 (-0.9 to 0.7); T=64 -0.1 (-1.9 to 1.7).
- At T=16 the typical RNN keeps all 16 steps above 0.1 (per model, 4 features: 6, 16, 16, 10, 16; 8 features: 16, 16, 15, 16, 11), the QRNN only 4 or 5: missing gates alone do not explain the short memory of the QRNN.
- New title, published references, Fed-QK-LSTM added. Not done: L-QLSTM (paywall, not read), new timing of the QRNN with 8 qubits at T=64.

### 6.37 Fairer classical block (B2), T=16, validation, 5 seeds; added after the final test, **not evaluated on the test people**
`results/runs_swap_fair/`, `configs/swap_fair/`, `FairBlock` in `src/quantum/swap.py`, comparison `review_check/compare_fair_block.py`. The block sees the same inputs as the frozen circuit (output j: inputs 0 to j+2). Nothing tuned.

| n | Fair block (params) | Frozen QLSTM (params) | QLSTM minus block (95%) | Rule fixed before |
|---|---|---|---|---|
| 4 | 81.4 +- 3.5 (132) | 88.5 +- 2.0 (132) | +7.1 (+2.4 to +11.9, Welch) | circuit better |
| 6 | 92.5 +- 1.5 (200) | 92.9 +- 0.9 (192) | +0.4 (-2.9 to +3.6, paired) | undecided |
| 8 | 91.3 +- 1.4 (268) | 92.3 +- 1.6 (252) | +0.9 (-2.4 to +4.3, paired) | undecided |

The clear advantage over the older, smaller block with 6 features (6.23, +2.8) is not found against this one. With 4 features one seed of the block is low (74.5), the four others are at 82.1 to 83.9.

### 6.38 QRNN with a trainable scale (B1), T=16, validation, 5 paired seeds; added after the final test, **not evaluated on the test people**
`h_t = tanh(k <Z> + b)`, k starts at 3, b at 0. `results/runs_qrnn_scale/`, `configs/qrnn_scale/`, analysis `review_check/analyse_qrnn_scale.py`. Nothing tuned.

| n | QRNN (params) | QRNN with scale (params) | Difference (95%, paired seeds) | Steps above 0.1, before / after |
|---|---|---|---|---|
| 4 | 78.2 +- 0.8 (54) | 72.5 +- 6.5 (56) | -5.7 (-13.7 to +2.2) | 5 / 13 |
| 6 | 78.8 +- 4.9 (78) | 79.3 +- 5.7 (80) | +0.5 (-7.3 to +8.3) | 4 / 13 |
| 8 | 82.1 +- 2.4 (102) | 82.6 +- 2.8 (104) | +0.6 (-2.9 to +4.1) | 4 / 16 |

The scale makes the typical memory much longer (k learned between 3.8 and 5.5) but no accuracy gain is shown at any size. The QLSTM stays clearly ahead of this QRNN: +16.0, +13.6, +9.7 (Welch, all clear).
So the missing scale contributes to the short memory, but a longer memory alone does not close the gap to the QLSTM at T=16. T=32 and 64 were not run.

### 6.39 Cross-validation over all 30 people (Part C), 6 features, T=16, 5 folds x 3 seeds; **added after the final test**
Plan fixed and committed before training (`c24d8d4`, `configs/crossval/plan.json`); `scripts/cross_validation.py stats`, `results/crossval/people.csv` and `differences.csv`. 60 runs, none failed.
Mean over the 30 people: LSTM 89.0 (222 params), fair classical block 88.9 (200), QLSTM 88.0 (192), QRNN 75.5 (78).

| QLSTM minus | All 30 people (95%) | QLSTM better for | 16 training | 5 validation | 9 test |
|---|---|---|---|---|---|
| LSTM (primary) | **-1.1 (-2.0 to -0.1)** | 11 of 30 | -0.1 | -0.7 | -3.0 |
| Fair block | -1.0 (-2.1 to +0.1) | 16 of 30 | -0.2 | -2.6 | -1.5 |
| QRNN | +12.5 (+11.0 to +14.0) | 30 of 30 | +12.4 | +12.6 | +12.5 |

The primary comparison confirms the final test: the LSTM is slightly but measurably ahead. The circuit is not better than the classical block. Secondary intervals are not corrected.
Limits: the design was developed on 21 of these people and the folds share training people, so the intervals are approximate. One size only.

## 7. Compute notes
- RT training speed at T=16, 4 processes at once, random data, training batches only: about 6 / 12 / 34 s per epoch for n = 4 / 6 / 8 qubits, peak memory 0.49 / 0.51 / 0.65 GB per process.
  Real n=4 runs took about 10.6 s per epoch, so expect up to 1.8 times these numbers.
- **Decision (2026-12-22): no GPU, everything runs on the laptop CPU.** The GPU figures below are kept for the record only.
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
