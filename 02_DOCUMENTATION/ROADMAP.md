# Roadmap: what is done, what is next

Written 2026-12-20. Details and numbers behind the "done" items are in `PROJECT_LOG.md`.
Rules that apply to every step: discuss designs before training; validation only during development; test set once at the end;
mean +- std over seeds; parameter counts next to every accuracy; no co-author lines in commits.

## A. Status at a glance
| Area | State |
|---|---|
| Data pipeline (HAR, T = 16/32/64, PCA to n features, split by person) | done, tested |
| Training/evaluation tooling, grid runner, aggregation, 9 tests | done |
| Majority baseline | done: 18.4% |
| Classical LSTM grid (T x hidden {4,6,8,16}, 4 features, 5 seeds) | done: main row hidden 4, T=16: 88.9 +- 1.4% |
| QLSTM code (`paper`, `concat_linear`) | written, **untrained**, known design issues (PROJECT_LOG 6.2) |
| Optional CUDA support | in repo; the fix that makes it work is on the second PC and **not yet pushed** |
| QLSTM results, QRNN, classical-swap, ablations, barren plateau, noise | not started |
| Final test evaluation | not started (deliberately) |
| Report, technical documentation, slides, demo, packaging | not started (about half of the grade) |

## B. Near future: the QLSTM ladder and its fair comparisons
All at T = 16, 4 PCA features, hidden 4, 4 qubits, 1 layer unless stated.

**Step 1. Implement the ladder (no training yet), with tests**
| Rung | Model | Notes |
|---|---|---|
| S0 | literal handout skeleton (read qubit 0 only, scalar gates) + minimal additions to make it trainable (autograd, `c0` vector of zeros, linear head) | tests: gate = `sigmoid(cos(x0+h0+theta00))`; 7 of 8 weights per gate have zero gradient; hidden elements stay identical |
| S1 | vector gates: read all qubits (current `paper`, 62 params) | test: output k = product of cosines; RZ weights have zero gradient at 1 layer |
| S2 | + gate scale `sigmoid(k * <Z>)` (fixed k or learned) | removes the 0.27-0.73 gate limit |
| S3 | + `concat_linear` (classical layers around the circuit, 286 params) | quantum share only 32 of 286 |
| S4 | + more layers / qubits | see grids below |
Add a `readout: qubit0|all` option and a `gate_scale` option to the cell; keep the handout-faithful rows as the main rows.

**Step 2. Baselines that make the comparison fair**
- LSTM twins with features = hidden = 6 and 8 (T=16); hidden 4 already exists (190 params).
- QRNN baseline (handout metric table): one circuit updates the hidden state per step, `|h_t> = U(x_t, h_{t-1})|0>`.
- Classical-swap control: the `concat_linear` cell with each circuit replaced by a classical block of the same input/output size (answers "does the quantum part matter?").
- Majority baseline: done.

**Step 3. Training setup decisions (open, see section F):** batch size and learning rate (1e-3 vs 1e-2 check on one seed, same check for the LSTM),
epoch cap and patience (patience 30 used for the LSTM), device. Any change of batch size/learning rate for the QLSTM means rerunning the matching LSTM twins
(a few minutes) so both sides are trained alike.

**Step 4. MVP result**
QLSTM `paper` 4 qubits (S0 to S3) vs LSTM hidden 4 (88.9 +- 1.4%), 5 seeds, validation only. Also the parameter-matched comparison: `paper` with 5 layers (190 params).
This is the first moment we learn whether the QLSTM learns at all; look at it before launching larger grids. Expectation (hypothesis): the 62-parameter `paper`
model lands below LSTM hidden 4.

## C. Mid future: ablation grids (one factor at a time; the full cross product of hidden x qubits x T = 36 configs is not affordable)
| Grid | Varies | Fixed | Configs | LSTM twin |
|---|---|---|---|---|
| A. Handout qubit ablation (`paper`) | qubits 4 / 6 / 8 with **features = hidden = qubits** (the skeleton indexes `x_t[i]` and `h_prev[i]` for every qubit, so all three must grow together; PCA to n features) | T=16, 1 layer | 3 | LSTM with F=H=n (6 and 8 to run) |
| B. Hidden size (`concat_linear`) | hidden 4 / 6 / 8 / 16 | 4 qubits, 4 features, T=16 | 4 | existing LSTM rows |
| C. Qubits only (`concat_linear`) | qubits 4 / 6 / 8 | hidden 4, 4 features, T=16 (isolates the circuit size) | 3 | existing LSTM hidden 4 |
| D. Time steps | T = 16 / 32 / 64 | 4 qubits, hidden 4 | 3 | existing LSTM rows |
Plus: layer ablation L = 1..5 at 4 qubits (include L=2: RZ weights are dead at 1 layer); encoding comparison `paper` vs `concat_linear` at 4/6/8 qubits;
optional "qubits + features" run (more qubits fed more PCA features) to separate circuit size from extra input information.
Caveat for grid A: going from 4 to 8 qubits also adds input features and memory, so accuracy gains cannot be attributed to qubits alone; the LSTM twins with the same
extra information are what separate the two. Cost: grows with qubits (state size) and linearly with T; the 8-qubit and T=64 rows are the slowest, so give them fewer seeds if needed (3 instead of 5).
Cell cost reference: PROJECT_LOG section 7.

**Further analyses (handout extensions and our additions)**
- Barren plateaus: gradient variance vs qubits (e.g. 2-10) and layers, random initialisation, local vs global cost.
- Simulated noise (replaces the IBM hardware run): depolarising and readout errors on trained circuits (PennyLane `default.mixed`, or Qiskit Aer noise models);
  evaluate on a validation subset at several noise levels. Qiskit transpilation can give hardware-realistic circuit depth for the report.
- Gate-scale (S2) as a labelled modification; initialisation scale and learning rate as small checks.
- Optional speed work: a PyTorch simulator specialised to our ansatz, validated against PennyLane, final numbers computed through PennyLane.

## D. Far future
1. **Optional second dataset:** IMDB with 64 tokens (the handout suggests it for consistency with Project 11): embedding -> projection to the model's feature size; LSTM, QRNN, QLSTM.
2. **Final evaluation, once:** freeze every model, evaluate on the official test set; report accuracy, macro-F1, AUC, confusion matrices, per-person accuracy,
   parameters, circuit gate count and depth, seconds per epoch (timed on one fixed device).
3. **If time allows:** subject-grouped cross-validation for the classical numbers; 9-channel LSTM and PCA-components checks (not planned, deliberately left out so far).
4. **Deliverables (handout section 3.4, grading grid in 3.7):**
   - Final report 15-20 pages, scientific-article structure (introduction, 1-2 pages state of the art, methodology, results with accuracy/F1/AUC/confusion matrices/ablations,
     discussion of NISQ limits, conclusion, at least 10 references), signed. 20 points.
   - Technical documentation 8-12 pages: circuit diagrams, technical choices, difficulties (noise, barren plateaus, transpilation), quantitative results. 10 points.
   - Oral defense: 10-15 slides, 20 min + 5 min questions, every member speaks, live demo appreciated; demo video 3-5 min. 10 points.
   - Ethics / limitations section (NISQ noise, scalability). 5 points. Declare any use of ChatGPT-like tools in a "Tools used" section; cite all borrowed code.
   - Packaging on a new flash drive: folder `PROJECT_<GroupNumber>_<ProjectTitle>/` with `01_REPORT ... 07_EXTRA` as in the handout, an uncompressed copy **and** a single `.rar`
     with identical content, README, `requirements.txt` with exact versions, `.ipynb` notebooks only and `.py` scripts only, Git history, presentation `.pdf` and `.pptx`, `demo_video.mp4`,
     dataset links, 3-4 peer-evaluation PDFs, labelled drive, 18-item checklist (handout 4.3). Group work: submission in the January 2027 exam session (confirm the exact date).
   - Colleagues will join later: group of 3 expects MVP + 1 extension, group of 4 MVP + 2 extensions; individual grades depend on Git contributions, so each member commits their own work.

## E. Risks
- Training time of the QLSTM (see compute notes); mitigate with fewer seeds for large configs, batch size choice, resumable runs, possibly a specialised simulator.
- The QLSTM may land well below the LSTM at equal size; this is a legitimate finding if the comparisons are fair and the limits are discussed.
- Dead weights / degenerate circuits at 1 layer (PROJECT_LOG 6.2): report them, include the 2-layer extension.
- Small validation set (5 people): results depend on who is in it; use per-person accuracy and, later, grouped cross-validation or the test set for final claims.
- Using a custom simulator must be disclosed and validated; the handout's tools are PennyLane/Qiskit.

## F. Open decisions
1. Is the gate-scale fix (S2) part of the main comparison or a labelled extra? (suggested: extra, handout-faithful rows stay main)
2. Seeds: 5 for 4-qubit rows; 3 or 5 for 6 and 8 qubits.
3. Batch size (64 as in the baseline vs 256 for speed) and learning rate; if changed, rerun the affected LSTM twins.
4. Epoch cap for the QLSTM (set from how the 4-qubit runs behave).
5. Which device for which rows; training times in the report come from one fixed device (handout metric is seconds per epoch).
6. Push the CUDA fix from the second PC (with a parity test) so the repo and that machine agree.
