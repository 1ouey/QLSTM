"""Exact closed form of the 1-layer gate circuit (same numbers as PennyLane, much faster).

Before the CNOT chain every qubit is independent, with a known Bloch vector. The chain
0-1, 1-2, ... turns the measurement of Z_k into Z_0 Z_1 ... Z_k, so with s_i = <Z_i> before the chain:

    <Z_k> = s_0 * s_1 * ... * s_k

Valid only for 1 layer, no noise. tests/test_qlstm.py checks outputs and gradients against PennyLane.
"""
import torch
from torch import nn


class FormulaVQC(nn.Module):
    """Drop-in replacement for circuits.make_vqc_layer: same weights, same initialisation, same output."""

    def __init__(self, n_qubits, n_layers, encoding="concat_linear", init_std=0.1,
                 readout="all", rot_order="ry_rz", memory_axis="RY"):
        super().__init__()
        if n_layers != 1:
            raise ValueError("simulator='formula' is only exact for n_layers=1; use 'pennylane'")
        self.n_qubits, self.encoding, self.readout = n_qubits, encoding, readout
        self.rot_order, self.memory_axis = rot_order, memory_axis
        self.weights = nn.Parameter(nn.init.normal_(torch.empty(n_layers, n_qubits, 2), std=init_std))

    def forward(self, inputs):
        n = self.n_qubits
        a = inputs[..., :n]
        ry, rz = self.weights[0, :, 0], self.weights[0, :, 1]
        # Bloch vector (bx, by, bz) of each qubit after the encoding
        if self.encoding == "paper" and self.memory_axis == "RX":
            m = inputs[..., n:]
            bx, by, bz = torch.sin(a), -torch.cos(a) * torch.sin(m), torch.cos(a) * torch.cos(m)
        else:
            if self.encoding == "paper":
                a = a + inputs[..., n:]                      # RY(x) then RY(h) = RY(x + h)
            bx, by, bz = torch.sin(a), torch.zeros_like(a), torch.cos(a)
        if self.rot_order == "rz_ry":                        # an RZ after the RY cannot change <Z>
            bx = bx * torch.cos(rz) - by * torch.sin(rz)
        s = bz * torch.cos(ry) - bx * torch.sin(ry)
        return s[..., :1] if self.readout == "qubit0" else s.cumprod(-1)
