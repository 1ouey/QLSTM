"""QRNN: one circuit per time step, no gates. The measured values of all qubits are the new memory.

    h_t = [<Z_1>, ..., <Z_n>] of circuit(x_t, h_{t-1})        (features = hidden = qubits = n)

Handout version (Project 11, listing 5, p. 44): RY(x), RY(h), weights RX then RY, CNOT chain, 1 layer, weights drawn
uniformly in [0, 2 pi]. Our additions there: autograd and a linear head for 6 classes (the listing returns the mean of h).
Improved version: exactly the circuit of the final QLSTM (2 layers, RZ before RY, RX for h, arctan, re-uploading).
New version: the circuit of the new QLSTM (improved, data encoded once, final RZ, RY rotation before measuring).
Option memory_range="learned": h_t = tanh(k <Z> + b), one trainable k and b (start memory_scale and 0), against h_t = <Z> ("fixed").
As in the listing the qubits are measured at every step, so the memory is classical (no quantum state is carried over).
"""
import math

import torch
from torch import nn

from .circuits import build_circuit, make_vqc_layer
from .statevector import StatevectorVQC


class QRNNClassifier(nn.Module):
    """Unroll the circuit over (B, T, n) and classify from the last hidden state."""

    def __init__(self, input_size=4, hidden_size=4, num_classes=6, n_qubits=4, n_layers=1, readout="all",
                 rot_order="rx_ry", memory_axis="RY", entangler="chain", reupload=False, final_rotation=False, angle_map="none",
                 init="normal", init_std=1.0, memory_range="fixed", memory_scale=1.0, simulator="pennylane", device="default.qubit", diff_method="backprop"):
        super().__init__()
        if not (input_size == hidden_size == n_qubits):
            raise ValueError("the QRNN needs input_size == hidden_size == n_qubits")
        if angle_map not in ("none", "arctan"):
            raise ValueError(f"unknown angle_map {angle_map!r}")
        if init not in ("normal", "uniform"):
            raise ValueError(f"unknown init {init!r}")
        if memory_range not in ("fixed", "learned"):
            raise ValueError(f"unknown memory_range {memory_range!r}")
        options = dict(readout=readout, rot_order=rot_order, memory_axis=memory_axis, entangler=entangler, reupload=reupload,
                       final_rotation=final_rotation)
        build_circuit(n_qubits, n_layers, "paper", **options)              # option checks
        if simulator == "pennylane":
            self.vqc = make_vqc_layer(n_qubits, n_layers, "paper", device, diff_method, init_std, **options)
        elif simulator == "statevector":
            self.vqc = StatevectorVQC(n_qubits, n_layers, "paper", init_std, **options)
        else:
            raise ValueError(f"unknown simulator {simulator!r}")
        if init == "uniform":
            nn.init.uniform_(self.vqc.weights, 0, 2 * math.pi)
        self.angle_map, self.hidden_size = angle_map, hidden_size
        self.head = nn.Linear(hidden_size, num_classes)
        self.memory_range = memory_range
        if memory_range == "learned":                                      # created last: same random start as "fixed"
            self.scale, self.bias = nn.Parameter(torch.tensor(float(memory_scale))), nn.Parameter(torch.tensor(0.0))

    def step(self, x, h):
        z = torch.cat([x, h], dim=-1)
        out = self.vqc(torch.atan(z) if self.angle_map == "arctan" else z)
        if self.memory_range == "learned":
            out = torch.tanh(self.scale * out + self.bias)
        return out.expand(-1, self.hidden_size)                            # readout="qubit0": one value for every slot

    def forward(self, x):
        h = x.new_zeros(x.shape[0], self.hidden_size)
        for t in range(x.shape[1]):
            h = self.step(x[:, t], h)
        return self.head(h)
