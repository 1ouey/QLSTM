"""Reference model: QLSTM as close as possible to Chen, Yoo, Fang, "Quantum Long Short-Term Memory" (arXiv 2009.01783).

v_t = [h_{t-1}, x_t], one value per qubit (hidden + features qubits).
VQC:  H, RY(arctan v), RZ(arctan v^2) on every qubit, then n_layers x [ CNOT i -> i+1, CNOT i -> i+2 (cyclic),
      RX, RY, RZ trainable on every qubit ] ; data encoded once ; <Z> of the first `hidden` qubits is read.
f, i, o = sigmoid(VQC1, 2, 4 (v)),  g = tanh(VQC3(v)),  c = f c + i g,  h = VQC5(o tanh(c)),  y = VQC6(o tanh(c)) on `hidden` qubits.
Our additions: a linear head on the last y (6 classes; the paper rescales one value) and the exact batched simulation.
"""
import pennylane as qml
import torch
from torch import nn

from .statevector import _rx, _ry, _rz


def cnots(n):
    """(control, target) pairs of one layer: distance 1, then distance 2, both cyclic."""
    return [(i, (i + d) % n) for d in (1, 2) for i in range(n)]


def _order(n):
    bits = (torch.arange(2 ** n)[:, None] >> torch.arange(n - 1, -1, -1)) & 1
    after = bits.clone()
    for control, target in cnots(n):
        after[:, target] ^= after[:, control]
    return torch.argsort((after << torch.arange(n - 1, -1, -1)).sum(-1)), 1 - 2 * bits


def simulate(v, weights, order, signs):
    """v (B, G, n), weights (G, L, n, 3) -> <Z> of every qubit (B, G, n)."""
    B, G, n = v.shape
    had = torch.tensor([[1, 1], [1, -1]], dtype=v.dtype, device=v.device) / 2 ** 0.5
    m = _rz(torch.atan(v ** 2)) @ _ry(torch.atan(v)) @ had.to(torch.complex64 if v.dtype == torch.float32 else torch.complex128)
    psi = m[:, :, 0, :, 0]
    for q in range(1, n):
        psi = (psi[..., None] * m[:, :, q, None, :, 0]).flatten(-2)
    for layer in range(weights.shape[1]):
        psi = psi[..., order]
        w = weights[:, layer]
        m = _rz(w[..., 2]) @ _ry(w[..., 1]) @ _rx(w[..., 0])            # (G, n, 2, 2)
        for q in range(n):
            psi = torch.einsum("gij,bgajc->bgaic", m[:, q], psi.reshape(B, G, 2 ** q, 2, -1))
        psi = psi.reshape(B, G, -1)
    return (psi.real ** 2 + psi.imag ** 2) @ signs.to(v.dtype)


def pennylane_circuit(n, n_layers):
    """The same circuit in PennyLane (used by the tests): (v, weights (L, n, 3)) -> list of <Z>."""
    @qml.qnode(qml.device("default.qubit", wires=n), interface="torch", diff_method="backprop")
    def circuit(v, weights):
        for i in range(n):
            qml.Hadamard(i)
            qml.RY(torch.atan(v[..., i]), wires=i)
            qml.RZ(torch.atan(v[..., i] ** 2), wires=i)
        for layer in range(n_layers):
            for pair in cnots(n):
                qml.CNOT(wires=pair)
            for i in range(n):
                qml.RX(weights[layer, i, 0], wires=i)
                qml.RY(weights[layer, i, 1], wires=i)
                qml.RZ(weights[layer, i, 2], wires=i)
        return [qml.expval(qml.PauliZ(i)) for i in range(n)]
    return circuit


class ChenQLSTM(nn.Module):
    def __init__(self, input_size=4, hidden_size=4, num_classes=6, n_layers=2, init_std=1.0):
        super().__init__()
        n = input_size + hidden_size
        self.hidden_size = hidden_size
        self.gates = nn.Parameter(nn.init.normal_(torch.empty(4, n_layers, n, 3), std=init_std))           # f, i, g, o
        self.outputs = nn.Parameter(nn.init.normal_(torch.empty(2, n_layers, hidden_size, 3), std=init_std))   # h, y
        self.head = nn.Linear(hidden_size, num_classes)
        for name, size in (("gate", n), ("out", hidden_size)):
            order, signs = _order(size)
            self.register_buffer(f"{name}_order", order, persistent=False)
            self.register_buffer(f"{name}_signs", signs, persistent=False)

    def step(self, x, h, c):
        v = torch.cat([h, x], -1)[:, None].expand(-1, 4, -1)
        z = simulate(v, self.gates, self.gate_order, self.gate_signs)[..., :self.hidden_size]
        f, i, g, o = z.unbind(1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        shown = (torch.sigmoid(o) * torch.tanh(c))[:, None].expand(-1, 2, -1)
        h, y = simulate(shown, self.outputs, self.out_order, self.out_signs).unbind(1)
        return h, c, y

    def forward(self, x):
        h = c = x.new_zeros(x.shape[0], self.hidden_size)
        for t in range(x.shape[1]):
            h, c, y = self.step(x[:, t], h, c)
        return self.head(y)
