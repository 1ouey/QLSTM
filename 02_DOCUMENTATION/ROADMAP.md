# Roadmap: what is done, what is next

Written 2026-12-20, updated 2026-12-26. Details and numbers behind the "done" items are in `PROJECT_LOG.md`.
Rules that apply to every step: discuss designs before training; validation only during development; test set once at the end;
mean +- std over seeds; parameter counts next to every accuracy; no co-author lines in commits.

## A. Status at a glance
| Area                                                                  | State                                                                                                       |
| --------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Data pipeline (HAR, T = 16/32/64, PCA to n features, split by person) | done, tested                                                                                                |
| Training/evaluation tooling, grid runner, aggregation, 26 tests       | done                                                                                                        |
| Majority baseline                                                     | done: 18.4%                                                                                                 |
| Classical LSTM grid (T x hidden {4,6,8,16}, 4 features, 5 seeds)      | done: main row hidden 4, T=16: 88.9 +- 1.4% (lr 0.001), 89.9 +- 0.9% (lr 0.01)                              |
| LSTM twins for 6 and 8 qubits, and hidden 2                           | done (PROJECT_LOG 5.4)                                                                                      |
| QLSTM `handout` and `improved` (`configs/qlstm/`), `concat_linear`    | implemented and tested; final design RT 84.4 +- 3.1% (5 seeds); handout 51.2 +- 0.4% (5 seeds) |
| Optional CUDA support                                                 | dropped (2026-12-22): everything runs on the laptop CPU                                                     |
| QLSTM sizes (4/6/8 qubits x T = 16/32/64) and ablation of RT           | done on validation, 5 seeds; best: 8 qubits, T=32, 91.6 +- 1.6%                                             |
| QRNN, classical-swap, barren plateau, noise                           | not started, see section A3                                                                                 |
| Final test evaluation                                                 | not started (deliberately)                                                                                  |
| Report, technical documentation, slides, demo, packaging              | not started (about half of the grade)                                                                       |

## A2. Models, settings and finished steps (takes priority over sections B and C where they differ; remaining work: section A3)
**Models.** RT (`improved` + re-uploading + arctan) is the main QLSTM; T (`improved` + arctan) is the 1-layer version the handout asks for. `handout` stays in the results and report as one reference row (4 qubits, T=16, 5 seeds) and is
not used in the ablations. Classical side: matching LSTMs; QRNN to do. `concat_linear` is an extra.

**Matching rule.** features = hidden = qubits = n. LSTM twins: n in {4, 6, 8} x T in {16, 32, 64} (190 / 378 / 630 params).
The old hidden 6 and 8 rows used 4 features, so they are not twins. No new hidden-16 runs (93.7% stays as a reference).

**Settings.** Batch 64, Adam, weight decay 1e-4, up to 300 epochs, patience 30, seeds 42, 7, 123, 2024, 99, 1 circuit layer.
LSTM: lr 0.01 (better in all 12 comparisons, 2026-12-25). QLSTM: 0.01 as well (79.0 against 76.6 at 0.001). RT has 2 circuit layers.

**Order.** Each step is agreed with the user before it starts.
1. [x] QLSTM `improved`, T=16, n=4, lr 0.001: 76.6 +- 3.2 (LSTM H4 88.9, LSTM H2 76.2, same settings)
2. [x] Formula checked against PennyLane on the 5 trained models: identical predictions
3. [x] LSTM twins (n = 4, 6, 8; T = 16, 32, 64) and hidden 2 (T=16), lr 0.001 and 0.01: PROJECT_LOG 5.4
4. [x] QLSTM `improved` (= A), T=16, n=4, lr 0.01: 79.0 +- 6.8 (LSTM H4 89.9, H2 81.7)
5. [x] Closing the gap at n=4. **Frozen: RT (re-uploading, 2 layers, + arctan), 84.4 +- 3.1** (PROJECT_LOG 6.11):
   - [x] B, ring entanglement: 76.3 +- 1.5, did not help (PROJECT_LOG 6.10)
   - [x] angle scaling 81.5, arctan (T) 80.1, both 78.5
   - [x] re-uploading alone 80.0, with arctan (RT) 84.4
   - not run: C (W layer) with its two controls
6. [x] Final design at other sizes: [x] `handout` row (T=16, n=4): 51.2 +- 0.4; [x] RT at T = 32 and 64 (n=4): 81.0 +- 2.0 and 83.1 +- 4.4 (PROJECT_LOG 6.13); [x] RT with n = 6 and 8 (T=16): 88.0 +- 1.8 and 88.3 +- 2.0; [x] LSTM hidden 3 (156 / 180 params): 91.7 and 91.0 (PROJECT_LOG 6.14)
7. [x] Ablation: RT minus one change at a time (T=16, n=4; full RT 84.4 +- 3.1): readout of qubit 0 only 66.4 +- 3.3; fixed gates 76.8 +- 4.1;
   RY before RZ 81.4 +- 2.3; RY for memory 82.8 +- 3.7; small start angles 85.3 +- 0.3; without arctan (R) 80.0; without re-uploading (T, 1 layer) 80.1
8. [x] RT with n = 6 and 8 at longer sequences: n=6 87.5 +- 4.3 (T=32), 87.7 +- 2.9 (T=64); n=8 **91.6 +- 1.6** (T=32), 89.8 +- 1.5 (T=64)

Everything else is in section A3.

## A3. Remaining plan in chronological order (2026-12-26, deadline 4 January 2027)
Each step is still agreed with the user before it starts. **[main]** = needed for the handout or for our main claims; **[optional]** = extra, dropped first if we fall behind.
The dates are targets.

**26 December: short checks on the QLSTM**
1. [x] [main] LSTM hidden 3 with 8 features, T=32 (180 params): same-size comparison for the best QLSTM
2. [x] [main] Two layers without re-uploading (T=16, n=4): is the gain from re-uploading or from the extra weights? Needs a small code option, checked against PennyLane
3. [x] [optional] 10 more seeds (15 in total) for RT and for RT without RZ first / RX memory / large start angles: are the small effects real?
4. [x] [optional] LSTM hidden 3 with 4 features, T=16 (132 params): same-size comparison for the 4-qubit QLSTM
5. [x] [main] Record the results of 26 December in PROJECT_LOG and CLAUDE.md; commit and push when the user asks

**26-27 December: QRNN**
6. [x] [main] QRNN: agree on the design, implement, test, train (5 seeds)

6b. [ ] [main] Screening of the circuit ideas, code ready, PROJECT_LOG 6.18: 42 runs with 4 qubits (laptop), 42 with 6 qubits (second PC, `SECOND_PC.md`); a winner is then tested with 8 qubits
6c. [ ] [main] Original (Chen) circuit as a reference, 5 seeds; QRNN ablation, 35 runs (second PC, after 6b); two features per qubit [optional]

**27-28 December: is the quantum part useful?**
7. [ ] [main] Classical-swap control: replace each circuit by a small classical block with the same inputs and outputs
8. [ ] [optional] `concat_linear` (286 params, 32 quantum), T=16, 4 qubits
9. [ ] [optional] Qubits alone: `concat_linear` with 4 / 6 / 8 qubits, features and hidden size fixed at 4
10. [ ] [optional] Layer study: 1 to 5 layers at 4 qubits, T=16
11. [ ] [optional] 1-layer version (T) with 6 and 8 qubits, T=16
12. [ ] [optional] Small start angles with 8 qubits, T=32 (overnight): is training steadier there too?

**28 December: how reliable and general are the results?**
13. [ ] [optional] Cross-validation by person (5 folds), 4-qubit RT and its LSTM
14. [ ] [optional] Less training data (25 / 50 / 100%), QLSTM and same-size LSTM
15. [ ] [optional] Data augmentation, both models
16. [ ] [optional] Patience 100 on a few runs: does early stopping cut the QLSTM short?
17. [ ] [main] Training time per epoch, each model measured alone (LSTM, QRNN, QLSTM 4 and 8 qubits; our simulator and PennyLane)
18. [ ] [main] Barren plateaus: gradient variance against the number of qubits and layers

**28-29 December: noise**
19. [ ] [main] Simulated noise on the trained models, no retraining: gate noise, readout error, limited shots; 4 qubits first, on validation people
20. [ ] [optional] Same study for 1 layer against 2 layers, and for 8 qubits if fast enough
21. [ ] [optional] Training with noise (slow; a small test only)
21b. [ ] [main] IBM Quantum run (handout extension "run on IBM Quantum and report noise"), decided 2026-12-26. Classification only, with the 4-qubit model
    trained in simulation; free plan, about 10 minutes of quantum time. Test the code on a noisy simulator first. Then A: about 100 single time steps
    (about 40 s), real against simulated circuit outputs; B: 20 full validation recordings (16 jobs in a row, about 2.5 min), agreement with the simulator.
    Do it by 30 December because of the queue. The IBM key never goes into the repository or the chat

**29 December: freeze**
22. [ ] [main] Freeze all models. Decide: which models and sizes go to the final test, start angles (default: keep the current design), number of epochs per model
    (proposed: median best epoch over the 5 seeds; to be agreed)

**29-30 December: final evaluation**
23. [ ] [main] Retrain every final model on train + validation people (21), preprocessing refitted on them, no early stopping, 5 seeds (overnight)
24. [ ] [main] Evaluate once on the 9 test people

**30 December - 1 January: analysis and report**
25. [ ] [main] Error analysis (confusion matrices, accuracy per person) and all figures
26. [ ] [optional] Statistical comparison of the models, seed by seed
27. [ ] [main] Report (15-20 pages, at least 10 references, "Tools used" section)
28. [ ] [optional] IMDB with 64 tokens, in the background, only if everything above is done

**2-3 January: other deliverables**
29. [ ] [main] Technical documentation (8-12 pages)
30. [ ] [main] Slides (10-15) and defense preparation
31. [ ] [main] Demo video (3-5 min)
32. [ ] [main] Packaging: folder, `.rar`, new USB drive, checklist

**4 January: deadline**

## B. Near future: the QLSTM ladder and its fair comparisons
All at T = 16, 4 PCA features, hidden 4, 4 qubits, 1 layer unless stated.

**Step 1. Implement the QLSTM versions (no training yet), with tests** (done 2026-12-22)
Decision 2026-12-22: the ladder below is replaced by three models: `handout` (= S0, 62 params), `improved` (68 params, PROJECT_LOG 6.5) and
`concat_linear` (286 params), plus an ablation removing one change at a time from `improved`. Table kept for history:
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
QLSTM 4 qubits (`handout`, `improved`, `concat_linear`) vs LSTM hidden 4 (88.9 +- 1.4%), 5 seeds, validation only. Also the parameter-matched comparison: `paper` with 5 layers (190 params).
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
- Simulated noise (before the small IBM run, step 21b): depolarising and readout errors on trained circuits (PennyLane `default.mixed`, or Qiskit Aer noise models);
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
     dataset links, 3-4 peer-evaluation PDFs, labelled drive, 18-item checklist (handout 4.3). Group work: submission deadline 4 January 2027.
   - Colleagues will join later: group of 3 expects MVP + 1 extension, group of 4 MVP + 2 extensions; individual grades depend on Git contributions, so each member commits their own work.

## E. Risks
- Training time of the QLSTM (see compute notes); mitigate with fewer seeds for large configs, batch size choice, resumable runs, possibly a specialised simulator.
- The QLSTM may land well below the LSTM at equal size; this is a legitimate finding if the comparisons are fair and the limits are discussed.
- Dead weights / degenerate circuits at 1 layer (PROJECT_LOG 6.2): report them, include the 2-layer extension.
- Small validation set (5 people): results depend on who is in it; use per-person accuracy and, later, grouped cross-validation or the test set for final claims.
- Using a custom simulator must be disclosed and validated; the handout's tools are PennyLane/Qiskit.

## F. Open decisions
1. (Closed 2026-12-22) The gate-range fix is part of the `improved` model, labelled as our modification and reported next to `handout`.
2. Seeds: 5 for 4-qubit rows; 3 or 5 for 6 and 8 qubits.
3. Batch size (64 as in the baseline vs 256 for speed) and learning rate; if changed, rerun the affected LSTM twins.
4. Epoch cap for the QLSTM (set from how the 4-qubit runs behave).
5. (Closed 2026-12-22) Device: laptop CPU (i5-1135G7) for all rows; training times (seconds per epoch) all come from it.
6. (Closed 2026-12-22) No GPU: the CUDA fix is not needed.
