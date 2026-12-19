"""QLSTM cell: the four LSTM gates are computed by four separate VQCs.

i_t = sigmoid(VQC_i(x_t, h_{t-1}))     f_t = sigmoid(VQC_f(...))
o_t = sigmoid(VQC_o(...))              g_t = tanh   (VQC_c(...))
c_t = f_t * c_{t-1} + i_t * g_t        h_t = o_t * tanh(c_t)       (c_t updated classically)

encoding="paper"         : [x_t, h_{t-1}] are written as RY angles directly (needs
                           input_size == hidden_size == n_qubits, no classical layers).
encoding="concat_linear" : Linear([x_t, h_{t-1}] -> n_qubits) before the VQC and
                           Linear(n_qubits -> hidden) after it (Chen et al. 2022 style).
"""
import torch
from torch import nn

from .circuits import make_vqc_layer

GATES = ("i", "f", "o", "c")


class QLSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size, n_qubits=4, n_layers=1,
                 encoding="concat_linear", device="default.qubit", diff_method="backprop"):
        super().__init__()
        self.hidden_size, self.encoding = hidden_size, encoding
        if encoding == "paper":
            if not (input_size == hidden_size == n_qubits):
                raise ValueError("paper encoding needs input_size == hidden_size == n_qubits")
        elif encoding != "concat_linear":
            raise ValueError(f"unknown encoding {encoding!r}")
        self.vqc = nn.ModuleDict({g: make_vqc_layer(n_qubits, n_layers, encoding, device, diff_method)
                                  for g in GATES})
        if encoding == "concat_linear":
            self.pre = nn.ModuleDict({g: nn.Linear(input_size + hidden_size, n_qubits) for g in GATES})
            self.post = nn.ModuleDict({g: nn.Linear(n_qubits, hidden_size) for g in GATES})

    def _gate(self, g, z):
        if self.encoding == "paper":
            return self.vqc[g](z)
        return self.post[g](self.vqc[g](self.pre[g](z)))

    def forward(self, x, state):
        h, c = state
        z = torch.cat([x, h], dim=-1)
        i = torch.sigmoid(self._gate("i", z))
        f = torch.sigmoid(self._gate("f", z))
        o = torch.sigmoid(self._gate("o", z))
        g = torch.tanh(self._gate("c", z))
        c = f * c + i * g
        h = o * torch.tanh(c)
        return h, c


class QLSTMClassifier(nn.Module):
    """Unroll a QLSTMCell over (B,T,F) and classify from the last hidden state."""

    def __init__(self, input_size=4, hidden_size=4, num_classes=6, **cell_kwargs):
        super().__init__()
        self.cell = QLSTMCell(input_size, hidden_size, **cell_kwargs)
        self.head = nn.Linear(hidden_size, num_classes)
        self.hidden_size = hidden_size

    def forward(self, x):
        b = x.shape[0]
        h = x.new_zeros(b, self.hidden_size)
        c = x.new_zeros(b, self.hidden_size)
        for t in range(x.shape[1]):
            h, c = self.cell(x[:, t], (h, c))
        return self.head(h)
