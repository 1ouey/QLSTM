# Literature report: Quantum LSTM on UCI HAR (search done 2026-12-26)

## How to read this

Read status of each source:
- **[MOST]** most of the main text read as extracted PDF text.
- **[PART]** PDF text extracted, abstract plus targeted passages (keyword extracts) read. Not read cover to cover.
- **[PAGE]** web page read through an automatic page summariser, not raw text.
- **[SNIPPET]** only a search result or abstract page seen. Open it before citing any detail.
- **(own)** = my calculation or inference, not a claim from a paper.

Many sources are preprints from 2026 that are not peer reviewed. Venues marked † are from general knowledge, not checked here.

---

## 1. QLSTM / QGRU / QRNN variants, and whether our fixes are new

### 1.1 The original QLSTM already has two of our "fixes"
Chen, Yoo, Fang, *Quantum Long Short-Term Memory*, arXiv [2009.01783](https://arxiv.org/abs/2009.01783), ICASSP 2022. **[PART]**
- Encoding: H, then RY(arctan(x_i)), then RZ(arctan(x_i^2)). arctan is chosen because inputs are in R, not [-1, 1].
- Variational block (depth 2): CNOTs at distance 1 and 2, cyclic, then R(alpha, beta, gamma) about x, y, z.
- Z is measured on **every** qubit.
- "2 parameters for the final scaling" are counted (146 = 6 x 4 x 2 x 3 + 2). The text does not say where they act.
- Baseline: LSTM, 166 parameters. No swap control.
- **(own)** If the z rotation is applied last, the last-layer gamma of each qubit commutes with Z and is dead. The original circuit then has the same flaw as the handout, in milder form. Check the gate order in their code before writing this.

So all-qubit readout and arctan **restore** the original design. They are not innovations.

### 1.2 Learned scale and bias on gates
- **Wu and Goan, *Quantum Recurrent Unit (QRU)***, arXiv [2601.18164](https://arxiv.org/abs/2601.18164), 2026. **[PART]** This gives our exact argument: a [-1, +1] output "caps the achievable classification confidence (sigmoid(±1) ≈ 0.73/0.27)", which "motivated the trainable scaling parameter". They use it at the **classifier output**, not in LSTM gates. They then **removed** it for hardware, because scaling lets near-zero outputs look good in simulation although they "fall within the noise floor".
- **Tiwari et al., controlled QGRU-QLSTM evaluation**, Research Square [rs-10524017](https://www.researchsquare.com/article/rs-10524017/v1), 2026, preprint. **[MOST]** Gate = sigmoid(W_post q + b_post). Our sigmoid(k<Z>+b) is the scalar special case of this.
- **Cao et al., L-QLSTM**, Quantum Machine Intelligence 5:26, 2023, [doi](https://doi.org/10.1007/s42484-023-00115-2). **[SNIPPET]** Linear layers before and after each circuit.
- **Skolik et al.**, *Quantum agents in the Gym*, Quantum 2022, arXiv [2103.15084](https://arxiv.org/abs/2103.15084). **[PART]** Trainable weights on circuit outputs because a circuit's output range is fixed.
- **Jerbi et al.**, *Parametrized Quantum Policies for RL*, arXiv [2103.05577](https://arxiv.org/abs/2103.05577), NeurIPS 2021†. **[PART]** Trainable observable weights and input scaling, with ablation: fixing the output weights generally lowers performance or convergence speed.
- **Chen et al.**, *Learning to Measure QNNs*, arXiv [2501.05663](https://arxiv.org/abs/2501.05663). **[PART]** Pauli outputs are confined to [-1, 1], which "poses a restriction"; learns the observable.

### 1.3 Dead final rotation (RZ before a Z measurement)
- **Funcke et al.**, *Dimensional Expressivity Analysis*, Quantum 2021, arXiv [2011.03532](https://arxiv.org/abs/2011.03532). **[PART]** General method for finding superfluous parameters.
- **Tan**, arXiv [2512.14701](https://arxiv.org/abs/2512.14701). **[PART]** For a diagonal observable a terminal RZ layer has identically zero gradient; a quarter of EfficientSU2 parameters are inert in that case; removing them is "free and safe".
- **Srivastava et al.**, arXiv [2507.22043](https://arxiv.org/abs/2507.22043). **[SNIPPET]** Same commutation argument in phase estimation.
- I found **no QLSTM paper** that points this out.
- **(own)** Tiwari's circuit ends with Rot = RZ RY RZ, then a CNOT ring, then Z. A CNOT ring maps Z to products of Z, so the RZ applied last is dead: 4 of 36 parameters per gate. Their "exact" 36 = 36 match is really 32 live against 36. This shows the check matters.

### 1.4 Separate axes for x and h
- QRU encodes two values per qubit with RX and RY, each angle = w*x + b with trainable w and b. In the passages I read, data and hidden state sit on **different** qubits (separate data and hidden registers).
- Papers that concatenate [x, h] use a linear layer or separate qubits.
- I found no QLSTM that puts x_i and h_i on RY and RX of the same qubit. Our effect is not significant (1.0 point), so do not present it as a contribution.

### 1.5 QRNN naming: important
- **Li et al.**, *QRNNs for Sequential Learning*, arXiv [2302.03244](https://arxiv.org/abs/2302.03244). **[PART]** Data register plus hidden register; the hidden state stays **quantum** (partial measurement). Encoding RY(arccos x), replicated.
- **Bausch**, *Recurrent QNNs*, arXiv [2006.14619](https://arxiv.org/abs/2006.14619). **[PART, abstract]** Also a coherent quantum cell.
- Our QRNN measures all qubits and feeds the **values** forward. QRU calls this "measurement results feedforward". Our model is a hybrid Elman-type RNN, not Li's or Bausch's QRNN.

### 1.6 Other variants seen
- Ceschini et al., QGRU, J. Phys. Commun. 8, 085004 (2024), [doi](https://doi.org/10.1088/2399-6528/ad6db7). **[PART]** One circuit fewer, about 25% faster than QLSTM; claims to beat classical with "the same magnitude of parameters".
- Sadeghi Garjan et al., QPRU, arXiv [2609.04354](https://arxiv.org/abs/2609.04354). **[PART]** Two circuits per cell.
- Chen et al., Recursive QLSTM, arXiv [2606.24932](https://arxiv.org/abs/2606.24932). **[PART, abstract]**
- Zhou et al., QLSTM guidelines, arXiv [2406.08982](https://arxiv.org/abs/2406.08982). **[PART]** Conceptual; no ablation found in the passages read. Low value.
- Xu et al., QLSTM for batteries, arXiv [2604.20438](https://arxiv.org/abs/2604.20438). **[PART]** See 2.3 and 6.1.

---

## 2. Critical results and how controls were built

### 2.1 Controls on recurrent models (closest to us)
**Maheshwari et al.**, arXiv [2611.15298](https://arxiv.org/abs/2611.15298), Nov 2026. **[MOST]**
- Control cLSTM-S: each 2-qubit circuit becomes u -> tanh(A u/||u|| + b), A in R^(2x4). It keeps the same input normalisation and the same [-1, 1] output range. 2,097 against 2,105 parameters.
- Everything else shared: interface layers, optimiser, learning rate, stopping rule, seeds.
- 10 seeds, paired Wilcoxon, Holm correction on three primary comparisons.
- QLSTM against control: p = 0.92. "No evidence of a quantum accuracy or parameter-efficiency advantage."
- Only 48 of 2,105 parameters are quantum, so their test is weaker than ours can be.

**Tiwari et al.** (above). **[MOST]**
- QLSTM control core: tanh(W2 tanh(W1 u + b1)), exactly 36 parameters = the circuit's 36.
- 10 seeds. QLSTM RMSE 1.048 ± 0.054, control 1.060 ± 0.033, two-sided paired t p = 0.50. Compact LSTM 1.393.
- Their reading: the gain over the compact LSTM comes from the architecture, not the circuit. For QGRU they report a 5.5% gain with p = 0.10, not significant.
- Lesson: beating a size-matched LSTM is not evidence for the circuit. Both comparisons are needed.

### 2.2 Controls in other settings
- **Bowles, Ahmed, Schuld**, *Better than classical?*, arXiv [2403.07059](https://arxiv.org/abs/2403.07059), 2024. **[PART]** 12 quantum models, 160 datasets. Classical models win overall. Removing entanglement often gives equal or better accuracy, **but it does hurt the data re-uploading classifier**. They swap the quantum layer of a hybrid for a classical layer. They also show **positivity bias**: tuning many quantum designs against one untuned baseline can reverse the true ranking.
- **Freinberger and Moser**, arXiv [2601.04732](https://arxiv.org/abs/2601.04732), 2026. **[PART]** Medical signals and images. Best hybrids are comparable to classical; in most cases replacing matched classical layers with circuits lowers performance. Bounding the input (pi*tanh) helped significantly on all datasets. Entanglement: small, non-significant trend.
- **Chen and Kuo, QASA**, Quantum Sci. Technol. 2026, arXiv [2504.05336](https://arxiv.org/abs/2504.05336). **[PART]** 40-parameter classical low-rank map against a 36-parameter circuit: equal error. The gain came from the bottleneck, not from quantum effects.
- **Fellner et al.**, arXiv [2504.12416](https://arxiv.org/abs/2504.12416), Mach. Learn.: Sci. Technol. **[PART]** 27 forecasting tasks, 10 initialisations, median and MAD. QLSTM and QRNN are the worst models. The best quantum models are those with classical linear layers.
- **Fulton et al.**, arXiv [2608.07822](https://arxiv.org/abs/2608.07822), 2026. **[PART]** Product-state circuit, entangled circuit and quaternion networks compared. Entanglement helps a little on grey images and hurts by 9.25 points with pretrained features. Only 3 to 5 seeds.

### 2.3 Papers claiming a quantum gain (cite fairly)
- Xu et al. 2604.20438: about 20% lower MAE than LSTM. Only 3 seeds. Their classical-nonlinearity control (Linear-LayerNorm-GELU-Linear) comes with no parameter count in the parts I read.
- QuanTiMedAI, arXiv [2608.06294](https://arxiv.org/abs/2608.06294). **[PART]** AUROC 0.852 (605 parameters) against 0.835 for a size-matched LSTM. No circuit-swap control found in the parts read.

### 2.4 Theory on simulability
- **Schreiber, Eisert, Meyer**, *Classical surrogates*, arXiv [2206.11740](https://arxiv.org/abs/2206.11740). **[PART]** Re-uploading models are truncated Fourier series and can be replaced after training. No quantum advantage seen in their tests.
- **Cerezo et al.**, *Does provable absence of BPs imply classical simulability?*, arXiv [2312.09121](https://arxiv.org/abs/2312.09121). **[PART]** Strong evidence that many provably plateau-free circuits are classically simulable, with stated caveats.
- **(own)** Our 1-layer circuit is an exact case. After the CNOT chain, <Z_j> = product of single-qubit expectations for qubits 0..j, so it costs O(n) classically. Our "formula" simulator is such a surrogate. At 4 to 8 qubits the 2-layer circuit is trivially simulable too.

### 2.5 Recommended swap test for our model
The parameter total 100/144/188 matches 4 gates x 4n angles + 3 x (k, b) + (n+1) x 6 head weights. So each circuit has **4n parameters**, 2n inputs and n outputs in [-1, 1]. Any control must respect that.

Keep unchanged: arctan on x and h, k and b, cell equations, head, optimiser, learning rate, epochs, stopping, seeds, data. Replace only the circuit.

| Control | Definition | Parameters per gate | Question |
|---|---|---|---|
| **A. No CNOTs** | same circuit, CNOTs removed | 4n (all live) | Does entanglement matter? |
| **B. Chain (main control)** | y_i = tanh(a_i x'_i + c_i h'_i + d_i y_(i-1) + e_i), y_(-1) = 0 | 4n - 1 live | Does the circuit beat a plain classical block of the same size with the same information flow? |
| **C. Rank-1 dense (optional)** | y = tanh(U (V [x', h']) + b), V: 1 x 2n, U: n x 1 | 4n | Same size, published-style low-rank block |

Notes (own):
- A removes entanglement **and** all mixing between features inside the gate. If A loses, that may only mean mixing matters. B has mixing without quantum effects, so A and B must be read together.
- A full dense block tanh(W[x', h'] + b) has n(2n+1) = 36 parameters at n = 4 against 16. That is not matched.
- Name B as the primary control before running it. Same number of seeds as the QLSTM (15 at n = 4).
- State a margin in advance, for example ±2 points. "Not significant" alone does not prove equality.

---

## 3. UCI HAR and similar data

### 3.1 Quantum models
- **Ren et al., QCLHAR**, Smart Health 36, 100574 (2025), [pdf](https://www.eng.auburn.edu/~szm0001/papers/chase25.pdf). **[MOST]** UCI HAR **F1 94.13%** (six classes). Classical SimCLR 94.08, supervised 96.12. The circuit (8 qubits, 8 parameters) is only a projection head used in pre-training and **discarded** afterwards; a 4-layer CNN does the classification. **Random** 64/16/20 split of windows with 50% overlap, so the same people (and overlapping signal) can be in train and test. Not comparable to ours.
- **Hsu et al., federated quantum-kernel LSTM**, arXiv [2508.06078](https://arxiv.org/abs/2508.06078). **[PART]** RealWorld HAR dataset, not UCI HAR. 95% against 90%, 137,996 parameters.
- Quantum-inspired SVM on UCI HAR (98%), and qutrit kernels on 2 or 3 HAR classes (arXiv 2607.23683). **[SNIPPET]** Do not cite without opening.
- **I found no QLSTM or QRNN on six-class UCI HAR with a person-wise split.** Safe wording: "to our knowledge, after a targeted search".

### 3.2 Classical references on the official person-wise split
- **Anguita et al.**, ESANN 2013, [pdf](https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf). **[PART]** 96% on 2,947 test windows, SVM on hand-made features. The dataset README says 70% of the **volunteers** are for training (**[PAGE]**).
- **Zhao et al., Deep-Res-Bidir-LSTM**, arXiv [1708.08989](https://arxiv.org/abs/1708.08989). **[PART]** Baseline LSTM **90.77%**, bidirectional 91.09%, deep residual 93.57%. Test matrix has 2,947 windows, which matches the official split. **Best reference point for a plain LSTM on raw signals.**
- **Mekruksavanich and Jitpattanakul**, Sensors 2021, [PMC7956629](https://pmc.ncbi.nlm.nih.gov/articles/PMC7956629). **[PAGE]** Vanilla LSTM (94 units): 96.54% with 10-fold, **92.62%** with leave-one-subject-out. About 4 points of optimism on this same dataset. Re-read the table before quoting.
- **Kusupati et al., FastGRNN**, NeurIPS 2018, [pdf](https://proceedings.neurips.cc/paper_files/paper/2018/file/ab013ca67cf2d50796b0c11d1b8bc95d-Paper.pdf). **[PART]** "HAR-2": FastGRNN 95.59% in 3 KB, LSTM 93.65% in 74 KB. **Trap:** the suffix seems to be the number of classes (Google-12, Google-30, MNIST-10), so this is probably a 2-class version. Do not compare with our 6-class numbers.
- **Tello et al., *Too Good To Be True***, arXiv [2310.11950](https://arxiv.org/abs/2310.11950). **[PART]** Sliding windows plus random k-fold overestimate HAR accuracy. Cite to justify the split by person.

Our numbers are **validation** accuracy on 5 people. Published numbers are test accuracy on 9 people. Do not put them in one table until our test run is done.

---

## 4. Re-uploading: explaining our null result

- **Pérez-Salinas et al.**, Quantum 4, 226 (2020), arXiv [1907.02085](https://arxiv.org/abs/1907.02085). **[PART]** Origin of the method; one qubit with many uploads can classify.
- **Schuld, Sweke, Meyer**, PRA 103, 032430 (2021), arXiv [2008.08605](https://arxiv.org/abs/2008.08605). **[PART]** The model is a Fourier series; repeating the encoding widens the available frequencies.
- **Bowles et al.** **[PART]** Ablation of the re-uploading classifier: the **trainable rescaling of inputs** and the mixing of encoding with trainable layers are crucial. We have no trainable input scale.
- **Jerbi et al.** **[PART]** Trainable input scaling generally helps.
- **Arias Alamo et al., *Is Data-Reuploading Really a Cheat Code?***, 2025, [pdf](https://www.scitepress.org/Papers/2025/135550/135550.pdf). **[PART]** One to two layers helps; no expressibility gain beyond two; trainability falls with depth.
- **Wang, Tao, Wu**, arXiv [2505.20337](https://arxiv.org/abs/2505.20337). **[PART]** With many encoding layers on few qubits and high-dimensional data, predictions approach random guessing; recommends wider, not deeper. This concerns deep encoding, so it is background, not the explanation for 2 layers.

Suggested explanation (own, label it as a hypothesis):
1. The second layer helps (5.0 points) and re-uploading does not (-0.7). The gain comes from extra trainable, entangling gates, not from seeing the data twice.
2. Two uploads raise the maximum frequency per input from 1 to 2. arctan keeps angles in (-pi/2, pi/2), at most half a period, where the second frequency adds little.
3. The recurrence already feeds past inputs back at every step.
4. Without a trainable input scale, one ingredient that made re-uploading work elsewhere is missing.

A cheap test for later: a learned scale per input. That changes the frozen design, so call it future work.

---

## 5. Barren plateaus

### 5.1 Sources
- **McClean et al.**, arXiv [1803.11173](https://arxiv.org/abs/1803.11173), Nat. Commun. 2018†. **[PART]** Variance of one partial derivative against qubits (even n, 2 to 24) and against layers, semi-log plot. Angles uniform in [0, 2pi).
- **Cerezo et al.**, arXiv [2001.00550](https://arxiv.org/abs/2001.00550), [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7979934/). **[PART]** Global observables: plateau at essentially any depth. Local observables: at worst polynomial decay for depth O(log n).
- **Holmes et al.**, arXiv [2101.02138](https://arxiv.org/abs/2101.02138). **[PART]** More expressive circuits have flatter landscapes.
- **Larocca et al., review**, arXiv [2405.00781](https://arxiv.org/abs/2405.00781). **[PART]** A plateau is defined as exponential concentration **with n**. Shallow circuits with local measurements avoid it.
- **Wang et al., noise-induced plateaus**, arXiv [2007.14384](https://arxiv.org/abs/2007.14384). **[PART]** Gradients vanish exponentially if depth grows linearly with n under local Pauli noise.
- **Xing et al.**, arXiv [2607.12100](https://arxiv.org/abs/2607.12100), 2026. **[PAGE, first half]** Coherent QRNNs: without parameter sharing, gradient variance decays exponentially with sequence length; with sharing, polynomially. **Applies to quantum hidden registers, not to our measure-and-feed-forward cell.**
- **PennyLane demo**, [link](https://pennylane.ai/demos/tutorial_barren_plateaus/). **[PAGE]** 200 random circuits per size, 2 to 6 qubits, one parameter, straight-line fit on a log scale.
- QASA 2504.05336: gradient variance for 4 to 12 qubits; 1 layer mild decay, 4 layers exponential.
- I found no gradient study of a QLSTM.

### 5.2 Our circuit contains local and global readouts at once
CNOT chain 0->1->...->n-1: Z on qubit j becomes Z_0 Z_1 ... Z_j before the chain. Qubit 0 is a local readout and qubit n-1 a global one, in the same circuit.

Quick check (own): plain numpy, final gate order, 400 random draws, angles uniform in [0, 2pi), inputs arctan(N(0,1)), gradient of the first RY angle on qubit 0. Script: temporary, not kept.

| Layers | n | Var, readout qubit 0 | Var, last qubit |
|---|---|---|---|
| 1 | 2 | 0.354 | 0.144 |
| 1 | 4 | 0.362 | 0.0159 |
| 1 | 6 | 0.375 | 0.0021 |
| 1 | 8 | 0.366 | 0.00053 |
| 2 | 2 | 0.167 | 0.078 |
| 2 | 4 | 0.152 | 0.0217 |
| 2 | 6 | 0.165 | 0.0051 |
| 2 | 8 | 0.183 | 0.0018 |

The last qubit loses roughly a factor 0.4 (1 layer) or 0.5 (2 layers) per added qubit; qubit 0 stays flat. This matches Cerezo's local/global picture. It is a small check: redo it properly for the report.

### 5.3 Protocol to follow
- n = 2, 4, 6, 8, 10 (12 if cheap); L = 1, 2, 4, 8.
- 500 random initialisations, uniform [0, 2pi). Repeat with our real initialisation (std 1.0).
- Gradient of <Z_j> for j = 0, middle and last, with respect to a fixed early angle that is not dead (first-layer RY on qubit 0).
- Plot variance on a log scale, fit log Var against n, report the slope with a bootstrap interval.
- One extra figure: gradient of the real loss through the full QLSTM at T = 16, 32, 64. This also contains ordinary vanishing gradients through time, so do not call it a barren plateau.
- Wording: "at 4 to 8 qubits this does not prevent training; the trend shows what would happen at larger n".

---

## 6. Noise and hardware

### 6.1 Published noise and hardware results
- **QASA** **[PART]**, closest hardware precedent. Trained model frozen, inference only, ibm_fez (Heron r2), 320 circuits (16 windows x 20 tokens), 2,048 shots, one Sampler job, **no mitigation**. Mean |error on <Z>| 0.021 to 0.027. Task error +7.5% and +25%. **248 s of QPU time per run**, within the free budget. Tokens are independent, so there is no feedback of noisy states.
- **QRU** **[PART]**, closest recurrent precedent.
  - Test accuracy in simulation 95.69% falls to 91.38% (noise model) and 87.93% (fake backend) on one task; 97.09% falls to about 50% on MNIST 3 vs 5.
  - A fitted noise model <O>_noisy = alpha <O> + Gaussian, used in training, recovers most of it.
  - Real hardware, single step: deviation -78% with readout mitigation only, -65% to -71% with ZNE. Their circuit had **174 CZ gates**. Ours has 6 CNOTs per gate circuit at n = 4, so expect far less damage.
  - They compare the hardware state to the simulator in two ways: per step with the same hidden state, and over the whole sequence. **No systematic error accumulation** over 8 steps, but with only one sample per device and strong mitigation (QESEM; 4,301 s QPU for one run).
- **QuantumNAT**, DAC 2022, arXiv [2110.11331](https://arxiv.org/abs/2110.11331). **[PART]** Noise acts as y -> gamma*y + beta on measured values. Rescaling after measurement compensates much of it.
- **Xu et al.** 2604.20438: QLSTM with bit-flip noise p = 0.01, 0.02, 0.05: smooth degradation (R² 0.9977 to 0.9957).
- **Bose and Faryad**, arXiv [2604.11541](https://arxiv.org/abs/2604.11541). **[PART]** Depolarising p = 0.05 collapses a small classifier (test about 39%). p = 0.05 is far above current gate errors.
- **Kreplin and Roth**, arXiv [2306.01639](https://arxiv.org/abs/2306.01639). **[PART]** Shot-noise error falls as 1/sqrt(shots); regularising output variance in training reduces it.

### 6.2 Realistic error rates
Third-party hourly log of IBM calibration data, reading of 2026-12-17, [link](https://github.com/Flingocho/ibm-quantum-calibration) **[PAGE]**:

| Device | Type | Median 2-qubit error | Median readout error | Median T1 |
|---|---|---|---|---|
| ibm_fez | Heron r2 | 0.24% | 0.96% | 157 µs |
| ibm_kingston | Heron r2 | 0.17% | 1.06% | 269 µs |
| ibm_boston | Heron r3 | 0.11% | 0.44% | 262 µs |

QASA measured on ibm_fez: readout 1.1e-2, 1-qubit 3.1e-4, 2-qubit 2.6e-3, T1 136 µs, T2 99 µs.

ibm_marrakesh was retired on 2026-12-15 and the 127-qubit ibm_brussels and ibm_strasbourg in April 2026 ([list](https://quantum.cloud.ibm.com/docs/en/guides/retired-qpus) **[PAGE]**). No 127-qubit device appears in IBM's current example list, so use Heron values, not Eagle.

### 6.3 Open Plan rules
- "Workloads on the Open Plan can run only in job mode or batch mode"; no sessions. [link](https://quantum.cloud.ibm.com/docs/en/guides/run-jobs-session) **[PAGE]**
- 10 minutes of QPU time per 28-day rolling window. [link](https://quantum.cloud.ibm.com/docs/en/guides/max-execution-time) **[PAGE]**
- Batch: maximum 10 minutes for Open, and it deactivates after 1 minute without a queued job. [link](https://quantum.cloud.ibm.com/docs/en/guides/run-jobs-batch) **[PAGE]**
- Instances only in us-east. [link](https://quantum.cloud.ibm.com/docs/en/guides/plans-overview) **[PAGE]**
- Extra 180 minutes over 12 months exists, but needs a non-trial account **and** 20 minutes already used within 12 months. [link](https://www.ibm.com/quantum/blog/open-plan-updates) **[PAGE]** So it will not help before 4 January unless the account already qualifies.
- ibm_kingston is open to Open Plan users (same page).
- Time estimate: about 2 s per (sub-)job + 0.00035 s x executions. [link](https://quantum.cloud.ibm.com/docs/en/guides/estimate-job-run-time) **[PAGE]** Check: 320 x 2,048 gives 231 s; QASA reported 248 s.
- Estimator default resilience level 1 = readout mitigation (TREX); level 2 adds ZNE and gate twirling. Dynamical decoupling and twirling are options for both Sampler and Estimator. The page names no Open Plan limit. [link](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/estimator-noise-management) **[PAGE]**
- PennyLane `qiskit.remote` works, but its page does not document batching. [link](https://docs.pennylane.ai/projects/qiskit/en/latest/devices/remote.html) **[PAGE]**
- Parallel circuits: crosstalk is the risk; leave idle qubits between blocks. Niu and Todri-Sanial, Quantum 2023, [link](https://www.quantum-journal.org/papers/q-2023-02-16-925/) **[PAGE, abstract]**.

### 6.4 Simulated noise study
- Inference only, on already trained models. All 5 to 15 seeds, not the best one.
- Separate sweeps: (a) depolarising after each 2-qubit gate, p = 0, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.05 (1-qubit = p/10); (b) readout flip 0, 0.005, 0.01, 0.02, 0.05; (c) shots 128, 512, 1,024, 4,096, exact.
- One combined "Heron-like" point: 2-qubit 0.25%, 1-qubit 0.03%, readout 1%, 1,024 shots.
- Report accuracy, mean |error on <Z>| per qubit, and the distance between noisy and clean hidden state against time step. The last curve answers the accumulation question.
- Compare with the learned gate in mind: an error d on <Z> moves the gate by at most k*d/4. Large learned k makes the model more fragile. Report the learned k values.
- Free mitigation: replace <Z> by <Z>/gamma, with gamma per qubit fitted on **training** sequences.
- The last qubit depends on every qubit before it, so expect it to be the noisiest.

### 6.5 IBM run
Circuit: 4 gate circuits on 4 separate lines of 4 neighbouring qubits, idle qubits in between. A CNOT chain needs no SWAP on a line. One Sampler shot gives all 16 values.

Two experiments (own budget from IBM's formula, 20 sequences x 16 steps, 1,024 shots):
1. **Open loop**: hidden states taken from the simulator. 320 circuits in **one** job: about 117 s. Measures error per circuit.
2. **Closed loop**: hidden states from the hardware. Step t+1 needs step t, so **16 jobs in sequence**, 20 circuits each: about 147 s. Measures accumulation.

Total about 265 s, leaving room for a small pilot (2 sequences) and readout calibration.
- Do the open loop first. If the queue is long, it alone gives a complete result.
- Closed loop: submit in job mode. A batch would expire between steps if the queue is slow.
- Transpile locally, choose qubits from the same day's calibration, save raw counts and calibration data.
- Rehearse the full script on a fake or noisy simulator before using any QPU time.
- Turn on dynamical decoupling; correct readout from calibration circuits. Skip ZNE and PEC: too expensive here.
- 20 sequences give accuracy only to about ±8 points (own, binomial at 85%). Report agreement with the simulator and |error on <Z>| as main results, not accuracy.
- Choose the sequences from validation people by a fixed rule before looking at results. The test people stay untouched.

---

## 7. Initialisation, optimisation, seed variance

- **Zhang et al.**, Gaussian initialisation with variance O(1/L), arXiv [2203.09376](https://arxiv.org/abs/2203.09376). **[PART]** **Grant et al.**, identity blocks, arXiv [1903.05076](https://arxiv.org/abs/1903.05076). **[PAGE, abstract]** Both target deep circuits. Our own ablation (0.1 points for large initial angles) says it does not matter at 2 layers.
- **Izmailov et al., SWA**, arXiv [1803.05407](https://arxiv.org/abs/1803.05407). **[PAGE, abstract]** Averaging weights late in training: nearly free. Could lower seed variance; must be applied to LSTMs too.
- Averaging the predictions of several seeds is also cheap, but gives a bigger model, so size comparisons change.
- **Measurement normalisation**, arXiv [2612.02989](https://arxiv.org/abs/2612.02989), Dec 2026. **[PART]** Dividing the output vector by its norm raises gradient variance and test accuracy in their tests. Future work.
- Trainable input scaling: see section 4. Future work.
- Recommendation: change nothing in the frozen design.

---

## 8. Reporting practice

- **Bouthillier et al.**, *Accounting for Variance in ML Benchmarks*, MLSys 2021†, arXiv [2103.03098](https://arxiv.org/abs/2103.03098). **[PART]** Report P(A > B), the chance that one run of A beats one run of B, with a bootstrap interval; call a result meaningful around 0.75. Also vary the data split, not only the seed.
- **Colas et al.**, *How Many Random Seeds?*, arXiv [1806.08295](https://arxiv.org/abs/1806.08295). **[PART]** Welch's t-test or bootstrap intervals; correct for multiple comparisons; in their example 5 seeds missed a real effect 51% of the time and 10 seeds 19%.
- **Bowles et al.**: positivity bias (section 2.2).
- Common criticisms: full-size baselines only, few seeds, no swap control, tuning only the quantum model, simulation presented as hardware evidence.

For us:
- (own) With a seed SD of 3 points, 15 seeds per arm detect a gap of about 3 points (80% power, 5% level); 5 seeds only about 6. So 3.3 and 4.0 are borderline at 15 seeds, and 1.0 or less cannot be resolved.
- Use Welch or permutation tests and Holm correction over the ablation rows.
- Seeds do not capture differences between people. Validation is 5 people. Add per-person accuracy, or resample people.
- State openly how many QLSTM variants were tried on the validation people compared with the LSTM. The single final test on 9 people is the protection.

---

## 9. What contradicts or limits what we do

1. Our fixes are mostly known or restore the original QLSTM (section 1).
2. Calling our baseline "the QRNN of Li et al. or Bausch" would be wrong.
3. A size-matched LSTM alone cannot show what the circuit contributes.
4. The learned gate scale helps in simulation but amplifies hardware noise; QRU removed it for that reason.
5. Entanglement may not matter (Bowles, Fulton, Freinberger), though Bowles found it did for re-uploading.
6. The QRNN barren-plateau theorem does not cover our cell.
7. FastGRNN's 95.6% and QCLHAR's 94.1% are not comparable with our numbers.
8. Closed-loop hardware inference cannot run as one job.

---

## 10. Annotated references, ranked by usefulness

| # | Reference | Where in our report |
|---|---|---|
| 1 | Tiwari et al. 2026, rs-10524017 | Swap control design, discussion |
| 2 | Maheshwari et al. 2026, 2611.15298 | Swap control, statistics, conclusion |
| 3 | Bowles et al. 2024, 2403.07059 | Related work, no-entanglement control, bias |
| 4 | Chen, Yoo, Fang 2022, 2009.01783 | Background, what the handout changed |
| 5 | Wu and Goan 2026, 2601.18164 | Learned scale, noise, hardware protocol |
| 6 | Chen and Kuo 2026, 2504.05336 | IBM run, capacity-matched control |
| 7 | Cerezo et al. 2021, 2001.00550 | Barren plateau section, local/global |
| 8 | McClean et al. 2018, 1803.11173 | Barren plateau protocol |
| 9 | Fellner et al., 2504.12416 | Related work, negative results |
| 10 | Larocca et al., 2405.00781 | Barren plateau definitions |
| 11 | Zhao et al. 2017, 1708.08989 | LSTM reference on UCI HAR |
| 12 | Anguita et al. 2013 | Dataset |
| 13 | Tello et al. 2023, 2310.11950 | Why split by person |
| 14 | Schuld et al. 2021, 2008.08605 | Fourier view, re-uploading |
| 15 | Pérez-Salinas et al. 2020, 1907.02085 | Re-uploading |
| 16 | Bouthillier et al. 2021, 2103.03098 | Statistics |
| 17 | Funcke et al. 2021, 2011.03532 | Dead parameters |
| 18 | Skolik et al. 2022, 2103.15084 | Output range, learned gate |
| 19 | QuantumNAT 2022, 2110.11331 | Noise model, rescaling |
| 20 | Freinberger and Moser 2026, 2601.04732 | Role of the quantum part, input bounding |
| 21 | Arias Alamo et al. 2025 | Re-uploading null result |
| 22 | Schreiber et al. 2022, 2206.11740 | Classical surrogates, formula simulator |
| 23 | Ren et al. 2025, QCLHAR | Quantum work on UCI HAR |
| 24 | Li et al. 2023, 2302.03244 | QRNN definition |
| 25 | Bausch 2020, 2006.14619 | QRNN definition |
| 26 | Colas et al. 2018, 1806.08295 | Number of seeds |
| 27 | Cerezo et al., 2312.09121 | Simulability, conclusion |
| 28 | Xu et al. 2026, 2604.20438 | Opposing claim, QLSTM noise |
| 29 | Tan 2025, 2512.14701 | Inert final RZ layer |
| 30 | IBM documentation pages (section 6.3) | Hardware section, with access date |

---

## 11. Not verified

- Springer QLSTM drug-discovery paper (EPJ Quantum Technology, s40507-026-00467-1): page returned an error twice. It claims noise robustness.
- Cao et al. L-QLSTM: abstract-level information only.
- Exact gate order in Chen's code, and what the "2 parameters for the final scaling" do.
- FastGRNN HAR-2 class count: inferred from the name.
- Error rates come from a third-party log, not from IBM's own page.
- Which devices a given Open Plan account sees, and current queue times: check in the account.
- Venues marked †.
- Preprints from 2026 were not checked for later corrections.

---

## 12. Second search (2026-12-28): QRNN against QLSTM, and QLSTM with quantum memory

Collected by two search agents and **not re-read by us: open each paper before citing it**. [READ] = the agent read the relevant sections, [ABSTRACT] = abstract only.
No systematic search in Google Scholar, Scopus or IEEE full text, so "not found" is not proof.

### 12.1 QRNN against QLSTM
| Paper | QRNN type | What matters for us |
|---|---|---|
| Chen et al. 2022, [2211.02612](https://arxiv.org/abs/2211.02612) [READ] | measured each step, h_t = tanh(VQC(h, x)) | **Closest to our QRNN.** Trains QRNN, QGRU and QLSTM; forecasting, 4 qubits, T=4; sizes not matched, no seeds found. QLSTM has the lowest loss on 3 of 4 tasks, QRNN on 1 |
| Fellner et al., [2504.12416](https://arxiv.org/abs/2504.12416) [READ] | coherent memory | 27 forecasting problems, 10 initialisations. Average rank: LSTM and RNN first, plain QLSTM just above QRNN near the bottom. They link the QRNN's weakness to its few parameters |
| Viqueira et al. 2026, [2611.21552](https://arxiv.org/abs/2611.21552) [READ, most] | coherent memory | Recall falls with the required delay for quantum **and** classical models; no quantum model better overall |
| Takaki et al. 2021, [2012.11242](https://arxiv.org/abs/2012.11242); Li et al. 2023, [2302.03244](https://arxiv.org/abs/2302.03244); Bausch 2020, [2006.14619](https://arxiv.org/abs/2006.14619) [READ, part] | coherent memory | The other meaning of "QRNN" |
| I-Chi Chen et al. 2023, [2312.10242](https://arxiv.org/abs/2312.10242) [READ, part] | survey | States that QRNNs can be hybrid or purely quantum |

- Name for our model: **hybrid (measure-and-feed-forward) QRNN**, the counterpart of the QLSTM without gates, after Chen et al. 2022. No quantum state is carried between steps.
- QLSTM ahead of QRNN is the more frequent result, on thin evidence (forecasting, sizes not matched).
- Limits to state: 54 against 132 weights with 4 qubits; only n numbers carry the past (the QLSTM carries 2n); T also changes the pooling.
- Possible claim: "to our knowledge, no earlier work compares a hybrid QRNN and a QLSTM built from the same circuit on multi-class sequence classification".
- Forgetting over time is not a barren plateau; do not call it one.

### 12.2 QLSTM with quantum memory (no measurement between steps)
| Paper | What it is | Level |
|---|---|---|
| CoQS-LSTM 2025, [doi](https://doi.org/10.1109/aimlsystems67835.2025.11330282) | LSTM described as having no intermediate measurement, air quality data | ABSTRACT, paywalled |
| Li et al. 2025, QGRNN, IEEE TPAMI 47(4), [doi](https://doi.org/10.1109/TPAMI.2024.3519605) | Quantum state passed between cells, gates as circuits | ABSTRACT, paywalled |
| UMW-G 2026, [2610.12806](https://arxiv.org/abs/2610.12806) | Coherent memory with a learned channel per token, not an LSTM; preprint | READ |
| Nikoloska et al. 2023, TWI-QRNN, [2301.08173](https://arxiv.org/abs/2301.08173) | Coherent memory with a classical gate | READ, part |

- It exists, but no size-matched result was found where it clearly beats both a measured QLSTM and a classical LSTM.
- An LSTM cell cannot be copied directly: its cell state is used twice per step (no-cloning), and unitary steps alone cannot forget (a reset or a discarded qubit is needed).
- For us: future work, or the idea for a later paper (same circuit with quantum memory and with measured memory). The two paywalled papers must be read before claiming novelty.
