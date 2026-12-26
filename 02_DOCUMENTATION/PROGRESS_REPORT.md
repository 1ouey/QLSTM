# Progress report: Quantum LSTM on UCI HAR (Project 16)

Status on 2026-12-25. All scores are **validation** scores; the test set has not been used.
"+-" is the standard deviation over 5 seeds. Full details: `PROJECT_LOG.md`. Plan: `ROADMAP.md`, section A2.

## 1. Summary
- The handout's QLSTM hardly learns (**51.2 +- 0.4%**, 5 seeds). We found out why and made five changes.
- The improved QLSTM (68 parameters) reaches **76.6 +- 3.2%** with the LSTM's original settings (learning rate 0.001).
- An LSTM of similar size (82 parameters) gets 76.2 +- 5.6% with the same settings, and the LSTM with the same memory size (190 parameters) 88.9 +- 1.4%.
- For our 1-layer circuit we found an exact formula: same predictions as PennyLane, far faster training.
- With learning rate 0.01 it reaches **79.0 +- 6.8%**, against 81.7% (LSTM, 82 parameters) and 89.9% (LSTM, 190 parameters).
- A new entanglement pattern did not help (76.3 +- 1.5%).
- **Final design: data re-uploading + arctan (100 parameters) reaches 84.4 +- 3.1%**, comparable to the LSTM of similar size and 5.6 points below the LSTM with the same memory.

## 2. The task
A phone worn at the waist records 9 motion signals over 128 time steps. The model must recognise one of 6 activities: walking, going upstairs,
going downstairs, sitting, standing, laying. It is evaluated on people it has never seen: 16 people for training, 5 for validation, 9 for the final test.

Preprocessing, fitted on training people only: standardise each signal -> average 128 steps down to T = 16, 32 or 64 -> PCA to 4, 6 or 8 features -> standardise again.
At T = 16, 4 PCA features keep 72.9% of the variance.

## 3. How the QLSTM works
An LSTM reads the sequence step by step and keeps a memory of n numbers ("slots", the hidden size). At each step:

    f, i, o = gates between 0 and 1 (forget, input, output)
    c_new = f * c_old + i * candidate
    h_new = o * tanh(c_new)

In the QLSTM, the three gates and the candidate each come from their own 4-qubit circuit. After the last step, a linear classifier turns h into 6 scores.
Qubit i encodes feature x_i and memory value h_i, and its measurement drives slot i, so **features = hidden size = qubits**.

## 4. What was wrong with the handout's circuit
    handout, qubit i:  RY(x_i) - RY(h_i) - RY(theta_i) - RZ(phi_i) - CNOT chain - measure qubit 0 only

| #   | Weakness                                      | Reason                                                                                                                 |
| --- | --------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| 1   | All memory slots are identical                | One measured number is copied to every slot                                                                            |
| 2   | 7 of the 8 weights of each circuit do nothing | Qubit 0 is only ever a CNOT control, so the other qubits never affect it; RZ just before a Z measurement has no effect |
| 3   | Only 1 of the 4 features is used              | Same reason                                                                                                            |
| 4   | Input and memory are mixed up                 | RY(x) then RY(h) equals RY(x + h)                                                                                      |
| 5   | It forgets quickly                            | The circuit gives values in [-1, 1], so a gate stays in [0.27, 0.73]; 0.73^16 leaves 0.7% of the memory                |

Each handout gate reduces to `sigmoid(cos(x_0 + h_0 + theta_0))`. Our tests check these weaknesses, and that our handout version matches the handout's own code.

## 5. The five changes and why
    improved, qubit i:  RY(x_i) - RX(h_i) - RZ(phi_i) - RY(theta_i) - CNOT chain - measure every qubit

| #   | Change                                             | Why                                                                   | Extra parameters |
| --- | -------------------------------------------------- | --------------------------------------------------------------------- | ---------------- |
| 1   | Measure all qubits                                 | Each slot gets its own value; brings in the other qubits and features | 0                |
| 2   | RZ before RY                                       | The RY turns the effect of RZ into something measurable               | 0                |
| 3   | Encode memory with RX                              | A different axis from the input, so the circuit can tell them apart   | 0                |
| 4   | Gate = `sigmoid(k * value + b)` with k, b learned  | Gates can open and close fully                                        | 6                |
| 5   | Larger starting angles (spread 1.0 instead of 0.1) | RZ gradients were about 50 times weaker with small angles             | 0                |

Result: 8 of 8 weights per circuit work instead of 1, all 4 features are used, with the same circuit size (19 gates, depth 7).

## 6. The weights
### Where the parameters are (4 features, 4 slots)
| Part                                       | QLSTM handout      | QLSTM improved  | LSTM hidden 4 | LSTM hidden 2 |
| ------------------------------------------ | ------------------ | --------------- | ------------- | ------------- |
| Circuit angles (4 circuits x 4 qubits x 2) | 32 (only 4 active) | 32 (all active) | -             | -             |
| k and b (3 gates x 2)                      | -                  | 6               | -             | -             |
| Input weights                              | -                  | -               | 64            | 32            |
| Memory weights                             | -                  | -               | 64            | 16            |
| Biases                                     | -                  | -               | 32            | 16            |
| Classifier                                 | 30                 | 30              | 30            | 18            |
| **Total**                                  | **62**             | **68**          | **190**       | **82**        |

The two kinds of parameters do different jobs. An LSTM weight says how important one input is for one slot. A circuit angle shifts how one qubit responds and
cannot say "listen more to feature 3". So equal counts do not mean equal power, and we compare with both LSTMs: same memory (hidden 4) and similar size (hidden 2).

### What the QLSTM learned for k and b (5 seeds, learning rate 0.001)
| Seed | Forget k / b | Input k / b | Output k / b |
|---|---|---|---|
| start | 3.00 / 1.00 | 3.00 / 0.00 | 3.00 / 0.00 |
| 42 | 3.73 / 2.85 | 3.16 / 0.43 | 5.87 / 2.50 |
| 7 | 7.93 / 2.83 | 5.25 / 0.44 | 5.76 / 2.72 |
| 123 | 8.43 / 2.59 | 7.50 / 0.07 | 5.75 / 3.08 |
| 2024 | 5.86 / 3.62 | 5.70 / -0.77 | 7.04 / 2.91 |
| 99 | 2.55 / 2.58 | 5.43 / -0.07 | 4.11 / 3.37 |
| **mean** | **5.70 / 2.90** | **5.41 / 0.02** | **5.71 / 2.92** |

- With the mean values the forget gate can go from 0.06 to almost 1.00, against 0.27 to 0.73 in the handout.
- In all 5 seeds the forget bias rose from 1 to between 2.6 and 3.6: training pushed the model towards keeping its memory. This fits weakness 5,
  although only the ablation (removing one change at a time) can show how much each change matters.

## 7. Results so far
### 7.1 Pilot: handout against improved (T=16, batch 256, 100 epochs, 1 seed)
| Model | lr 0.001 | lr 0.01 |
|---|---|---|
| Handout (62) | 42.8% | 48.9% |
| Improved (68) | 69.8% | **82.0%** |

At 0.01 the handout version never recognises going upstairs or downstairs.

### 7.2 QLSTM against LSTM, identical settings (T=16, 4 features, batch 64, lr 0.001, up to 300 epochs, 5 seeds)
|              | QLSTM improved  | LSTM hidden 2   | LSTM hidden 4   |
| ------------ | --------------- | --------------- | --------------- |
| Parameters   | 68              | 82              | 190             |
| **Accuracy** | **76.6 +- 3.2** | **76.2 +- 5.6** | **88.9 +- 1.4** |
| Macro-F1     | 74.9            | 72.7            | 88.4            |
| AUC          | 0.955           | 0.958           | 0.985           |

| Recall (%) | Walking | Upstairs | Downstairs | Sitting | Standing | Laying |
|---|---|---|---|---|---|---|
| QLSTM improved | 78 | 60 | 45 | 89 | 87 | 91 |
| LSTM hidden 2 | 92 | 27 | 64 | 78 | 93 | 92 |
| LSTM hidden 4 | 95 | 82 | 77 | 95 | 87 | 94 |

Four of the five QLSTM runs had their best epoch between 273 and 300, so they were probably not finished learning.

### 7.3 LSTM baseline at lr 0.01 (5 seeds)
| LSTM                         | Params        | T = 16             | T = 32      | T = 64      |
| ---------------------------- | ------------- | ------------------ | ----------- | ----------- |
| 4 features, hidden 4         | 190           | 89.9 +- 0.9        | 91.0 +- 1.2 | 89.1 +- 2.1 |
| 6 features, hidden 6         | 378           | 95.4 +- 0.5        | 93.5 +- 1.6 | 93.4 +- 1.7 |
| 8 features, hidden 8         | 630           | 95.3 +- 1.2        | 96.2 +- 1.7 | 95.0 +- 1.5 |
| 4 / 6 / 8 features, hidden 2 | 82 / 98 / 114 | 81.7 / 85.1 / 88.3 | -           | -           |

lr 0.01 beat 0.001 in all 12 comparisons. Majority-class baseline: 18.4%.

### 7.4 QLSTM at lr 0.01, old and new entanglement (T=16, 5 seeds)
| Seed | A (chain) | B (ring) |
|---|---|---|
| 42 | 77.5 | 75.4 |
| 7 | 75.7 | 75.3 |
| 123 | 86.5 | 75.1 |
| 2024 | 86.6 | 76.9 |
| 99 | 68.7 | 79.0 |
| **Mean** | **79.0 +- 6.8** | **76.3 +- 1.5** |

B learns the training people as well as A but does worse on new people. The difference is small compared with the spread between seeds, so the safe conclusion is
that the new entanglement did not help. A remains the base design.

### 7.5 Angle encodings and re-uploading (T=16, lr 0.01, 5 seeds)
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

Re-uploading and arctan each add about 1 point to A; together they add 5.4 (RT). RT beats arctan alone on all 5 seeds and fits the training data better
(loss 0.34 against 0.45), which supports the idea that the 1-layer circuit was too limited. It was the best of 7 versions on the same validation people, so the
final test may give a slightly lower number.

### 7.6 Before and after (T=16, identical settings, 5 seeds)
| | Handout | Final (RT) |
|---|---|---|
| Parameters | 62 | 100 |
| Accuracy | 51.2 +- 0.4 | **84.4 +- 3.1** |
| Macro-F1 | 41.1 | 83.8 |
| Recall upstairs / downstairs | 4 / 0 | 75 / 71 |

### 7.7 Longer sequences (final QLSTM, 5 seeds)
| Time steps | QLSTM RT, seeds 42 / 7 / 123 / 2024 / 99 | RT accuracy | RT macro-F1 | RT AUC | LSTM hidden 4 | Gap |
|---|---|---|---|---|---|---|
| 16 | 89.6 / 81.8 / 81.5 / 86.0 / 83.0 | **84.4 +- 3.1** | 83.8 +- 3.1 | 0.978 | 89.9 +- 0.9 | 5.6 |
| 32 | 77.5 / 80.2 / 83.5 / 81.7 / 82.0 | 81.0 +- 2.0 | 80.3 +- 1.9 | 0.969 | 91.0 +- 1.2 | 10.0 |
| 64 | 89.1 / 84.0 / 83.6 / 75.5 / 83.5 | 83.1 +- 4.4 | 82.5 +- 4.6 | 0.972 | 89.1 +- 2.1 | 6.0 |

Longer sequences do not help the QLSTM, and the LSTM is ahead on every seed at every length.

| Mean loss at the best epoch (train / validation) | T=16 | T=32 | T=64 |
|---|---|---|---|
| QLSTM RT | 0.34 / 0.44 | 0.44 / 0.52 | 0.36 / 0.47 |
| LSTM hidden 4 | 0.25 / 0.31 | 0.25 / 0.30 | 0.26 / 0.36 |

The QLSTM underfits compared with the LSTM, and its result depends strongly on the starting weights. Both models overfit after their best epoch; early stopping limits it.
Possible causes (not tested yet): limited circuit outputs, a hard optimisation landscape, small size, few training people. Details in PROJECT_LOG 6.13.

### 7.8 Number of qubits (T=16, 5 seeds)
| Qubits = features = hidden | Params | Seeds 42 / 7 / 123 / 2024 / 99 | Accuracy | Macro-F1 | AUC | Loss train / val | Gates, depth | Min per run |
|---|---|---|---|---|---|---|---|---|
| 4 | 100 | 89.6 / 81.8 / 81.5 / 86.0 / 83.0 | 84.4 +- 3.1 | 83.8 +- 3.1 | 0.978 | 0.34 / 0.44 | 38, 13 | 18.6 |
| 6 | 144 | 85.7 / 90.0 / 90.1 / 87.8 / 86.6 | **88.0 +- 1.8** | 87.4 +- 1.9 | 0.986 | 0.27 / 0.34 | 58, 15 | 31.1 |
| 8 | 188 | 85.2 / 88.8 / 88.0 / 91.4 / 88.0 | **88.3 +- 2.0** | 87.9 +- 2.1 | 0.985 | 0.24 / 0.35 | 78, 17 | 77.2 |

| Features | QLSTM RT | LSTM hidden 2 | LSTM hidden 3 (closest size) | LSTM, same hidden size |
|---|---|---|---|---|
| 4 | 84.4 +- 3.1 (100) | 81.7 +- 4.2 (82) | not run (132) | 89.9 +- 0.9 (190) |
| 6 | 88.0 +- 1.8 (144) | 85.1 +- 1.8 (98) | **91.7 +- 1.8 (156)** | 95.4 +- 0.5 (378) |
| 8 | 88.3 +- 2.0 (188) | 88.3 +- 3.1 (114) | **91.0 +- 1.2 (180)** | 95.3 +- 1.2 (630) |

6 qubits is as good as 8 at a much lower cost. At almost equal size (hidden 3), the LSTM is about 3 to 4 points better, and the LSTM with the same memory about 7.
More qubits also means more features, memory and parameters, so the gain cannot be credited to the qubits alone.

## 8. The formula for the circuit
Before the CNOTs the qubits are independent, and the CNOT chain multiplies their values: output k = s_0 * s_1 * ... * s_k. We compute this directly
instead of simulating every gate. Outputs and gradients match PennyLane in our tests, and the 5 trained models give the same prediction for all 1,801 validation
recordings. An epoch takes about 2.8 s instead of about 42 s (batch 64).

Limits: 1 layer and no noise only. It must be disclosed, and it means that a 1-layer QLSTM **cannot show a quantum advantage**.
Training times in the final table must come from PennyLane.

## 9. New designs
**Remaining weakness (hypothesis).** With the chain 0-1, 1-2, 2-3, slot 0 only ever sees feature 0, and the last slot is a product of many values, which shrinks
towards 0 as qubits are added. The LSTM lets every slot use everything through weighted sums.

| Version | CNOTs | After the circuit | Params | Slot 0 / 1 / 2 / 3 receive |
|---|---|---|---|---|
| A (current) | 0-1, 1-2, 2-3 | k, b | 68 | s0 / s0s1 / s0s1s2 / s0s1s2s3 |
| B | 2-3, 1-2, 0-1, then 3-0 | k, b | 68 | s0s2s3 / s0s1 / s1s2 / s2s3 |
| C | as A | W layer | 142 | weighted sum of the outputs of A |
| B + C | as B | W layer | 142 | weighted sum of the outputs of B |

- **B** closes the loop: every slot receives all features within 3 time steps, products never exceed 3 values, and it costs one CNOT and no parameters.
- **W** (C and B + C) is a 4 x 4 matrix plus 4 biases after each circuit, replacing k and b (80 parameters instead of 6). It starts equal to the k, b version, and for a given
  seed all four versions start with the same circuit and classifier weights.

All four are implemented and tested against PennyLane. A and B are trained (section 7.4); C and B + C are not.
Selection rule fixed in advance: within about 2 points, take the version with fewer parameters; if the CNOT patterns are close, compare them at 8 qubits too.

### 9.1 Angle methods and re-uploading (results in 7.5)
| Version | Encoding | Params |
|---|---|---|
| A (current) | RY(x), RX(h) | 68 |
| S (scaling) | RY(w x), RX(w' h), w and w' learned, starting at 1 | 100 |
| T (arctan) | RY(arctan x), RX(arctan h) | 68 |
| ST (both) | RY(w arctan x), RX(w' arctan h) | 100 |
| R (re-uploading) | as A, but x and h are encoded again before a second circuit layer | 100 |
| RT (final) | R with arctan x and arctan h | 100 |

### 9.2 Every method: problem, discovery, reason
| Method | Problem it targets | How we found the problem | Why this method | Status |
|---|---|---|---|---|
| Measure all qubits | All memory slots identical | Read the handout code (one number for every slot), then confirmed that the 4 values stay equal | One measured value per slot | in A |
| RZ before RY | RZ weights do nothing | Computed the gradient of every weight: exactly 0 for RZ | A rotation after RZ makes its effect measurable, at no cost | in A |
| RX for the memory | Input and memory are mixed up | Two RY rotations add up; moving an amount from x to h left the output unchanged | A different axis keeps them apart | in A |
| Learned k and b | Fast forgetting | Computed the gate range: 0.27 to 0.73, so 0.7% of the memory is left after 16 steps | Lets the gates open and close fully | in A |
| Larger starting angles | RZ learns very slowly at first | Measured RZ gradients: about 50 times weaker with spread 0.1 than with 1.0 | Starts where the gradients are useful | in A |
| Learning rate 0.01 | Slow learning | Pilot, then 5-seed runs at 0.001: 4 of 5 were still improving at the 300-epoch limit | Larger steps | adopted, 76.6 -> 79.0 |
| Exact formula | PennyLane too slow (about 42 s per epoch) | While looking for a faster simulator, saw that the qubits are independent before the CNOTs | Same numbers, about 17 times faster per epoch | adopted, checked against PennyLane |
| B: ring CNOTs | Slot 0 only ever sees feature 0; long products shrink | Traced which features reach each slot for several CNOT patterns | All features reach all slots within 3 steps, no extra parameter | did not help: 76.3 against 79.0 |
| C: W layer | Slots get products, not weighted sums | Compared what each slot receives in the QLSTM and in the LSTM | Weighted sum of all circuit outputs | not trained; classical, needs controls |
| S: angle scaling | The circuit cannot give one input more importance than another | Counted parameters by role: the LSTM has 128 input and memory weights, the QLSTM none | One learned factor per angle, inside the encoding | 81.5; more parameters than arctan for +1.4 |
| T: arctan | Large inputs turn past half a circle and look like smaller ones | Angles are periodic; in the training data 0 to 1.9% of the values of each feature exceed pi, so a small effect is expected | Keeps angles within a quarter turn; used in the original QLSTM paper (Chen et al.) | 80.1, steadier; part of the final design |
| ST: both | S and T together | - | Bounded angles with learned importance | did not help: 78.5 |
| R: re-uploading | Only one product per slot; slot 0 sees only feature 0 | Same analysis as for B and C; training loss stayed high | Rotations after the CNOTs give sums of products, and all 16 weights per circuit work | alone 80.0; **with arctan 84.4 (final)** |

## 10. Limits of the current results
- Validation only, on 5 people; person 25 is much harder than the others.
- The pilot is a single seed. At lr 0.01 version A varies a lot between seeds (68.7 to 86.6); RT less (81.5 to 89.6).
- RT was selected among 7 versions on the validation people.
- Only two learning rates were tried.
- T = 32 and 64 were only run with 4 qubits; 6 and 8 qubits only at T = 16.

## 11. What is next
1. Done: final design frozen (RT).
2. Run it with 8 and 6 qubits, then at T = 32 and 64, against the LSTMs of section 7.3; 5-seed run of the handout version.
3. QRNN, ablation of the five changes, barren plateaus, simulated noise, PennyLane training times.
4. Final test, once, with all models frozen.
5. Report (15-20 pages), technical document (8-12 pages), slides, demo video.
