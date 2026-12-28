"""Classical-swap control: a small classical block in place of each circuit, everything else in the QLSTM unchanged.

    y_i = tanh(a_i x'_i + b_i h'_i + d_i y_{i-1} + e_i)        x', h' = the same input angles as the circuit

Like the CNOT chain, slot i sees the inputs 0..i, and the outputs are in (-1, 1) like <Z>. 4n - 1 weights per block (d_0 does
not exist), against 4n for the 2-layer circuit. Weights start from the same normal distribution as the circuit weights.
"""
import torch
from torch import nn


class ClassicalBlock(nn.Module):
    def __init__(self, n, init_std=1.0):
        super().__init__()
        self.n = n
        self.weights = nn.Parameter(nn.init.normal_(torch.empty(3, n), std=init_std))      # a, b, e
        self.chain = nn.Parameter(nn.init.normal_(torch.empty(n - 1), std=init_std))       # d_1 .. d_{n-1}

    def forward(self, z):
        a, b, e = self.weights
        s = (a * z[..., :self.n] + b * z[..., self.n:] + e).unbind(-1)
        y = [torch.tanh(s[0])]
        for i, d in enumerate(self.chain.unbind()):
            y.append(torch.tanh(s[i + 1] + d * y[-1]))
        return torch.stack(y, -1)
