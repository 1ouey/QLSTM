# How to raise the accuracy of the QLSTM (search and circuit analysis, 2026-12-26)

Status of sources: **[PART]** = PDF text extracted and the relevant sections, tables or abstract read, not cover to cover. **[SNIPPET]** = search result only. No paper was read cover to cover.
**(own)** = my calculation or judgement. "Expected gain" figures are my guesses, not measurements. No model was trained for this report.

## 1. Main conclusions
1. The circuit wastes capacity at the output. The CNOT chain makes the later memory slots nearly silent, and it gets worse with n. At n = 8, slots 4-7 of the candidate circuit have <Z> spread 0.06-0.10, against 0.36 for slot 0, in a trained model.
2. One scalar k per gate cannot repair this, because slots differ by up to a factor 6-9 in signal size. The candidate has no scale at all.
3. Only Z is read. X on the same qubits stays strong at every slot, because the chain turns X_k into a two-qubit term instead of a long product.
4. At n = 4 the input is a hard limit: 4 PCA features keep 73% of the variance. One qubit can carry two features at no extra parameter.
5. Entangler pattern, optimiser and initialisation look like small levers here.
6. The published evidence is mostly from other tasks. I found no paper testing these changes on a QLSTM for HAR.

## 2. Analysis of our circuit (own)
Scripts: temporary folder, not kept  (deps.py, ent.py, final_rot.py, diag.py, probe2.py). numpy, one thread. Probes use the 16 training people only.

### 2.1 Which slot sees which input
Chain 0->1->...->n-1: before the chain, Z_k corresponds to Z_0 Z_1 ... Z_k, and X_k to X_k X_(k+1).
- 1 layer: slot k sees features 0..k only.
- 2 layers: slot k sees 0..k+1. Slot 0 sees features 0 and 1 only, within one time step. Other features reach it only through h at later steps.

Random weights (std 1), 60 draws, RMS of the output per slot:

| n | Circuit, readout | RMS per slot | Effective number of inputs per slot |
|---|---|---|---|
| 4 | now, Z | 0.50 0.36 0.23 0.23 | 1.3 2.4 3.5 3.9 |
| 4 | now, X | 0.36 0.32 0.39 0.38 | 2.5 2.4 2.1 1.3 |
| 8 | now, Z | 0.52 0.37 0.24 0.16 0.11 0.08 0.06 0.06 | 1.2 ... 7.9 |
| 8 | now, X | 0.37 0.33 0.32 0.33 0.32 0.31 0.40 0.35 | 2.5 ... 1.0 |
| 8 | no CNOTs after last layer, Z | 0.51 0.37 0.28 0.27 0.25 0.22 0.23 0.36 | 1.0 to 2.2 |
| 8 | second chain reversed, Z | 0.06 0.08 0.09 0.12 0.19 0.24 0.40 0.36 | 7.8 ... 1.0 |
| 8 | Chen distance 1 and 2, Z | 0.06 to 0.15 | 3.2 to 7.1 |
| 8 | brick, Z | 0.20 0.47 0.22 0.47 0.25 0.48 0.24 0.45 | 1.2 to 2.6 |
| 8 | now + trainable RZ, RY after the last chain, Z | 0.46 0.33 0.26 0.23 0.19 0.18 0.23 0.18 | not computed |

The last row comes from a separate set of 60 draws.
Reading: there is a trade-off between mixing many inputs and keeping a usable signal. Reversing the second chain only moves the problem to the other end. Chen's denser pattern weakens every slot at n = 8. A final rotation fixes the weak slots and keeps the chain.

### 2.2 Trained models
| Model | Candidate <Z> spread per slot | Learned k (i, f, o), start 3 |
|---|---|---|
| n=4 T=16 seed 42 | 0.39 0.29 0.23 0.19 | 5.6, 10.9, 9.2 |
| n=4 seed 123 | 0.37 0.20 0.18 0.19 | 8.0, 6.9, 6.0 |
| n=4 seed 7 | 0.42 0.19 0.29 0.18 | 9.8, 7.0, 6.9 |
| n=8 T=16 seed 42 | 0.36 0.33 0.14 0.15 0.10 0.09 0.06 0.06 | 5.1, 6.1, 5.2 |

- Training pushes k to 1.7-3.6 times its start: the model wants a larger output range.
- Forget gates sit at 0.88-1.00, so long memory works. Retention is not the bottleneck.
- At n=8 mean |c| falls from 1.59 (slot 0) to 0.14 (slot 7). Eight qubits do not give eight equal memory slots.
- These are 4 models, so an illustration rather than a statistic.

### 2.3 What the readout throws away
Ridge classifier, 4 folds over training people. The circuits were trained on these people, so only differences are meaningful.

| Features | seed 42 | seed 123 | seed 7 |
|---|---|---|---|
| h_T (current) | 81.1 | 79.2 | 81.1 |
| h_T + time mean of all Z outputs | 86.2 | 80.8 | 81.4 |
| h_T + time mean of all X outputs (never read today) | 83.3 | 81.8 | 83.5 |
| h_T + both | 87.1 | 83.4 | 83.4 |
| h_T + time mean of h | 81.7 | 78.7 | 81.6 |

X carries 2.2 to 2.6 points of unused class information, although the circuits were never trained to put any there. Caveat: 16 more features are given to the probe. Averaging h over time adds almost nothing (-0.5 to +0.6) in models trained on h_T; retrained models could differ.

### 2.4 Input
| Probe on inputs only | Accuracy |
|---|---|
| n = 4 PCA features, mean + SD over time, T=16 | 66.1 |
| 6 features | 75.0 |
| 8 features | 73.8 |
| 9 channels, mean of windows + mean within-window SD | 74.6 |

PCA variance kept: 73% (4), 89% (6), 98% (8). Pooling to T=16 keeps only 50-63% of the variance of body acceleration y and z, body_acc_x and gyroscope y and z; T=32 keeps 72-89% of the body and gyroscope channels.
Our LSTM runs show the same: hidden 2 goes from 81.7 (4 features) to 88.3 (8), hidden 3 from 87.8 to 91.0.

### 2.5 Memory input
- After RY(x), RX(h) gives the Bloch vector (sin x, -cos x sin h, cos x cos h). Memory is multiplied by cos x, so a large input on a qubit mutes the memory on it.
- |h| < 1, so arctan(h) stays within +-45 degrees. arctan is not needed for h. Using (pi/2)*h would double the range at no parameter.

### 2.6 Seeds and training noise
Validation accuracy moves only 0.7-0.8 points over the 11 epochs around the chosen one (n=4), and the best epoch is only about 0.7-1.1 points better than the chosen one. The seed SD is 2.6. So the seed spread comes from different solutions, not from late noise. Weight averaging or better early stopping can gain about 1 point at most.

## 3. Evidence by topic

### 3.1 Encoding
- Practical insights study, arXiv [2506.20355](https://arxiv.org/abs/2506.20355) **[PART]**: hybrid image models, about 500 configurations. Encoding changes accuracy by over 30%, ansatz and measurement by less than 5%. PauliZ was generally the best measurement. This partly speaks against section 4's readout ideas.
- Bowles et al., [2403.07059](https://arxiv.org/abs/2403.07059) **[PART]**: in the re-uploading classifier, trainable input rescaling and interleaving are both crucial.
- Trainable frequencies: Jaderberg et al. [2309.03279](https://arxiv.org/abs/2309.03279) **[PART]** report gains. [2602.23409](https://arxiv.org/abs/2602.23409) **[PART]** finds that scales started at 1 rarely move. That may explain our weak scaling result (own).
- Dense angle encoding: [2409.00998](https://arxiv.org/abs/2409.00998) **[PART]**, quantum extreme learning, images: two features per qubit clearly beat single-angle encoding.
- Multispectral study [2604.26675](https://arxiv.org/abs/2604.26675) **[PART]**: 32 PCA components on 4 qubits by re-uploading different components per layer. PCA 8 -> 16: 95.07 -> 95.60, p = 0.004.
- Incremental uploading, Periyasamy et al. [2205.03057](https://arxiv.org/abs/2205.03057) **[PART]**: same idea; absolute accuracy about 60%.
- Blood cells [2611.18757](https://arxiv.org/abs/2611.18757) **[PART]**: incremental 0.830 against standard 0.804 macro-F1, confounded by a larger classical projection.
- Original QLSTM encoding H, RY(arctan x), RZ(arctan x^2): no ablation found.
- IQP/ZZ and amplitude encoding: no evidence of a gain in a recurrent cell. Amplitude encoding removes the norm, which carries activity intensity here (own).

### 3.2 Ansatz
- Data-informed ansatz [2611.05079](https://arxiv.org/abs/2611.05079) **[PART]**, 5 seeds: depth 1/2/3/5/8 gives 74.6/75.6/78.5/81.9/82.2. No re-uploading: -4.5. Single-qubit Z instead of Z products: 0.0.
- MIS-HEMT templates [2605.27420](https://arxiv.org/abs/2605.27420) **[PART]**: CNOT circuits do worse than CRZ/CRX in aggregate. Regression, 468 devices, not matched in parameters.
- QMLP [2206.01345](https://arxiv.org/abs/2206.01345) **[PART]**: CRX better than CROT; gains mixed with other changes.
- Sim et al. [1905.10876](https://arxiv.org/abs/1905.10876) **[PART]**: CRX more expressive than CRZ; expressibility saturates with depth.
- Hubregtsen et al. [2003.09887](https://arxiv.org/abs/2003.09887) **[PART]**: strong correlation of expressibility with accuracy for 1-2 layers.
- [2604.26675](https://arxiv.org/abs/2604.26675): ring against alternating, 0.03 points, no difference.
- DiffQAS-QLSTM [2508.14955](https://arxiv.org/abs/2508.14955) **[PART]**: a trained weighted mix of circuits beats 6 fixed designs on most forecasting tasks. Best fixed design differs by task. No seed spread seen; the mix has more circuits and parameters. Too costly for us.
- QASA [2504.05336](https://arxiv.org/abs/2504.05336) **[PART]**: more quantum layers did not help a transformer.

### 3.3 Readout (strongest direct evidence)
- **QRU [2601.18164](https://arxiv.org/abs/2601.18164), supplementary S4.1 [PART]**: closest to our cell, because measured values are fed forward and re-encoded. Z only against Z+X with a doubled hidden state: test MSE 1.70e-2 -> 2.26e-3 (-86.7%), SD 1.03e-2 -> 3.2e-3, 10 runs, 21 against 29 parameters. One toy forecasting task, early design.
- MORE [2307.11875](https://arxiv.org/abs/2307.11875) **[PART]**: three observables on the readout qubit beat Z alone in 37 of 45 MNIST pairs, +4.9% on average. The training method also differs.
- Cyberattack study [2611.00885](https://arxiv.org/abs/2611.00885) **[PART]**: most accuracy is lost at the readout. Co-trained linear head +9.2 points over qubit-0 parity. Advice: improve the readout before adding layers.
- Quantum measurement temperature [2606.22551](https://arxiv.org/abs/2606.22551) **[PART]**: a learned output scale reduces seed SD from above 5.8% in some settings to below 1%, and raises the mean. We already have the scalar version for three gates, none for the candidate.
- Measurement normalisation [2612.02989](https://arxiv.org/abs/2612.02989) **[PART]**: dividing outputs by their norm consistently helps on 10-class images (values only in figures).
- Learned observables [2501.05663](https://arxiv.org/abs/2501.05663) **[PART]**: gain reported. A rotation after the last CNOT is the cheap, hardware-ready version (own).
- Post-variational transfer learning, Sci. Rep. 2025, [doi](https://doi.org/10.1038/s41598-025-08887-2) **[PART]**: locality 1/2/3 observables 82.34/82.84/82.84. Correlators add little.
- Reservoir study [2607.09905](https://arxiv.org/abs/2607.09905) **[PART]**: ZZ correlators help against single Z but not against a matched classical model.

### 3.4 Cell
- QuanTiMedAI [2608.06294](https://arxiv.org/abs/2608.06294) **[PART]**: re-injecting x_t into an extra hidden-refinement circuit: AUROC 0.839 -> 0.852, 529 -> 605 parameters, 3 seeds. Mean-pool readout 0.838, but only 2 time steps, so uninformative for us.
- Recursive QLSTM [2609.20594](https://arxiv.org/abs/2609.20594) **[PART]**: MAE 4.14 -> 3.79 at window 16, 20 seeds. In the companion paper [2606.24932](https://arxiv.org/abs/2606.24932) **[PART]** the circuit angles are generated by a classical network. Against the user's preference.
- Greff et al. [1503.04069](https://arxiv.org/abs/1503.04069) **[PART]**: coupled gates and peepholes make no significant difference in LSTMs.
- QPRU [2609.04354](https://arxiv.org/abs/2609.04354), MP-QLSTM [2507.10876](https://arxiv.org/abs/2507.10876) **[PART]**: fewer circuits save parameters; MP-QLSTM about 1.5% lower loss than LSTM, using linear layers.
- Benchmark [2504.12416](https://arxiv.org/abs/2504.12416) **[PART]**: linear layers around the circuits improve QLSTM, and the authors credit the classical layers.
- Coherent QRNN [2510.25557](https://arxiv.org/abs/2510.25557) **[PART]**: competitive, but needs a classical network; 25 to 42 of 100 IMDB runs failed.
- Pooling: [2005.00159](https://arxiv.org/abs/2005.00159) **[PART]** large gains on long texts with little data. [1905.04293](https://arxiv.org/abs/1905.04293) **[PART]** mean pooling only slightly better than the last state on video activity data.
- Zhao et al. [1708.08989](https://arxiv.org/abs/1708.08989) **[PART]**: on UCI HAR bidirectional adds about 0.3 points, deep residual about 2.8.

### 3.5 Training
- Forget bias: Jozefowicz et al. 2015, [pdf](https://proceedings.mlr.press/v37/jozefowicz15.pdf) **[PART]**: 0.892 -> 0.902, 0.425 -> 0.444. We already start at b = 1.
- EMA [2411.18704](https://arxiv.org/abs/2411.18704) and SWA [1803.05407](https://arxiv.org/abs/1803.05407) **[PART]**: better generalisation on images. Little room here (2.6).
- Layerwise learning [2006.14904](https://arxiv.org/abs/2006.14904) **[PART]**: 8% lower generalisation error, for deep circuits with sampling noise. Not our situation.
- Quantum natural gradient: no classifier comparison found; needs a metric tensor per input. Skip.
- Quantum dropout [2205.11446](https://arxiv.org/abs/2205.11446) **[PART]**, [2310.04120](https://arxiv.org/abs/2310.04120) **[SNIPPET]**: treats overfitting; our small model underfits.
- Nothing found on warm-up or gradient clipping for quantum recurrent models.

### 3.6 Input side
- Um et al. [1706.00527](https://arxiv.org/abs/1706.00527) **[PART]**: rotation, permutation and time-warping raise accuracy 77.5 -> 86.9 on Parkinson wearables with a CNN; jitter fails. UCI HAR has a fixed waist position, and orientation separates sitting, standing and laying, so large rotations could hurt (own).
- No direct test of within-window SD features with a small LSTM on UCI HAR was found.

## 4. Candidate changes
Parameters at n = 4; the current model has 100. Gains are guesses for n = 4, T = 16 unless stated.

| # | Change | Definition | Parameters | Expected | Confidence | Cost | LSTM rerun |
|---|---|---|---|---|---|---|---|
| 1 | Two features per qubit | every layer: RY(arctan x_i), RX(arctan h_i), RZ(arctan x_(n+i)), then RZ(w), RY(w), chain; 2n input features, hidden n | 100 | +3 to +6 at n=4 | medium-high | ~same | yes: 8 features, hidden 4 (254). Hidden 2 (114) and 3 (180) exist |
| 2 | Scale and bias per slot | gate_j = sigmoid(k_j Z_j + b_j); candidate tanh(s_j Z_j); start k=3, s=1 | 122 | +1 to +3, more at n=8 | medium | same | no |
| 3 | Final rotation | RZ(a_j), RY(d_j) on each qubit after the last chain, then Z | 132 | +1 to +3, more at n=8 | medium | ~same | no |
| 4 | Z and X readout | read Z_j and X_j; hidden 2n; encode RY(x), RX(h_Z), RZ(h_X) | 124 | +2 to +4 | medium | slightly more | no: hidden 3 has 132 params, 87.8. Hidden 8 as same-memory reference |
| 5 | Third layer | one more encode + rotate + chain | 132 | +1 to +3 | medium-low | x1.4 | no |
| 6 | Within-window SD as input | PCA of window means plus PCA of window SDs, on the second axis of change 1 | 100 | +1 to +4 | medium-low | same | yes, all twins |
| 7 | Wider memory angle | RX((pi/2) h) instead of RX(arctan h) | 100 | 0 to +1 | low | same | no |
| 8 | Trainable entangler | CRX(w), started at pi, instead of CNOT | 124 | 0 to +2 | low | ~x1.3 | no |
| 9 | Head on [h_T, mean h] | linear head on both | 124 | 0 to +2 | low | same | yes |
| 10 | Seed ensemble | average the class probabilities of 5 trained seeds | 5 x | +1 to +3 | medium-high | none | yes, same for LSTM |

Notes
- Changes 1 and 4 both use the RZ axis and cannot be combined as written. With both, h_X would go on the second upload.
- Changes 2 and 3 attack the same weakness. Test each alone and together.
- CRX(pi) equals CNOT up to a phase on the control, so change 8 starts near, not exactly at, the current model.
- Parameters at n = 8 (now 188): change 2 238, change 3 252, change 4 236. LSTM with 8 features and hidden 4 has 254.

## 5. Proposed screening
**Selection data.** Do not select on the 5 validation people: RT was already chosen there. Make two inner splits from the 16 training people (train on 11, select on 5; no person in both selection sets; refit the preprocessing on the 11). The current validation people are then used once per finalist, and the test people stay untouched.

**Stage 1**, n=4, T=16: RT and changes 1, 2, 3, 4, 2+3, 5. Seven arms x 2 splits x 3 seeds = 42 runs. At 15-20 minutes per run and 4 in parallel: about 3 to 4 hours. Fixed settings, no tuning per arm.
Keep an arm if it beats RT by at least 2 points on average and is ahead on both splits. Keep at most two.
**Stage 2**, n=4, T=16: the kept arms and their combination, original split, 10 seeds (101-110, RT exists). About 1 hour per arm.
**Stage 3**, n=8, T=32: the single best design, original split, 5 seeds. About 2 h per run, so 4 to 5 hours.
Stop after stage 1 if nothing passes. Stop everything on 29 December.

**Unfreeze only if** the stage 2 gain is at least 3 points (standard error about 1.0 with 10 against 15 seeds) **and** the stage 3 mean is at least 93.6 (RT 91.6 + 2) with no more than one of the 5 validation people getting worse by over 2 points. At stage 3 the standard error is about 1.1, so +2 is suggestive, not proof.
If only one condition holds: keep RT as the main model and report the new design as a labelled extension.
Report the number of variants tried. The final test on 9 people gives the unbiased result.

**Cost of unfreezing.** The 3 x 3 size table, ablation, noise study and IBM circuit all describe RT. Cheapest option: keep them for RT and add the new design at two sizes (n=4 T=16, n=8 T=32).

## 6. Avoid
- Ring or Chen's distance-1-and-2 CNOTs: ring gave nothing at 1 layer; at n=8 the dense pattern weakens all slots.
- Reversing the second chain with Z readout: moves the weak slots to the other end.
- ZZ correlators: little evidence, many values.
- Linear layers around the circuits, or a classical network that generates angles: works in papers, but the gain is credited to the classical part.
- Coupled gates, peepholes, fewer circuits: they save parameters, not errors.
- Natural gradient, layerwise training, new initialisations, quantum dropout: aimed at problems we do not have.
- Amplitude and IQP encoding: no support in this setting.
- Architecture search and coherent quantum memory: too slow or too unstable for the deadline.
- Strong rotation augmentation: may erase posture information.

## 7. Not verified
- No proposed change was trained. All expected gains are guesses.
- No source tests changes 1 to 4 on a QLSTM for activity recognition. The QRU result is one toy regression task.
- Linear probes were run on training people already seen by the models.
- Trained-model statistics cover 3 models at n=4 and one at n=8, T=16. The best model (n=8, T=32) was not inspected.
- Run times are extrapolated from existing logs.
- Values shown only in figures (measurement normalisation, Bowles ablation) were not extracted.
