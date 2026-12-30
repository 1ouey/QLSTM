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


class FairBlock(nn.Module):
    """Second control, as wide as the frozen circuit (2 layers + final rotation):

        u_j = tanh(a_j x'_j + b_j h'_j + e_j)
        y_j = tanh(c_j u_j + d_j y_{j-1} + p_j u_{j+1} + q_j u_{j+2})        terms outside 0..n-1 do not exist

    Output j sees the inputs 0 .. min(j+2, n-1), like the circuit. 7n - 4 weights per block (6n for the circuit).
    """

    def __init__(self, n, init_std=1.0):
        super().__init__()
        def new(*shape):
            return nn.Parameter(nn.init.normal_(torch.empty(*shape), std=init_std))
        self.n = n
        self.weights = new(4, n)                                   # a, b, e, c
        self.chain = new(n - 1)                                    # d_1 .. d_{n-1}
        self.next1, self.next2 = new(n - 1), new(n - 2)            # p_0 .. p_{n-2}, q_0 .. q_{n-3}

    def forward(self, z):
        a, b, e, c = self.weights
        u = torch.tanh(a * z[..., :self.n] + b * z[..., self.n:] + e)
        s = (c * u + nn.functional.pad(self.next1 * u[..., 1:], (0, 1))
             + nn.functional.pad(self.next2 * u[..., 2:], (0, 2))).unbind(-1)
        y = [torch.tanh(s[0])]
        for j, d in enumerate(self.chain.unbind()):
            y.append(torch.tanh(s[j + 1] + d * y[-1]))
        return torch.stack(y, -1)
