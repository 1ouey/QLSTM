"""Small exact simulator for our gate circuits with any number of layers (same numbers as PennyLane).

Faster because the four gates of a cell run as one batch, the rotations of a qubit are merged into one 2x2 matrix,
and the CNOTs are a reordering of the amplitudes. No noise. tests/test_qlstm.py checks it against PennyLane.
"""
import torch
from torch import nn

from .circuits import cnot_pairs


def _matrix(a, b, c, d):
    return torch.stack([torch.stack([a, b], -1), torch.stack([c, d], -1)], -2)


def _ry(t):
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    return torch.complex(_matrix(c, -s, s, c), torch.zeros(*t.shape, 2, 2, dtype=t.dtype, device=t.device))


def _rx(t):
    c, s, o = torch.cos(t / 2), torch.sin(t / 2), torch.zeros_like(t)
    return torch.complex(_matrix(c, o, o, c), _matrix(o, -s, -s, o))


def _rz(t):
    c, s, o = torch.cos(t / 2), torch.sin(t / 2), torch.zeros_like(t)
    return torch.complex(_matrix(c, o, o, c), _matrix(-s, o, o, s))


def _tables(n, entangler):
    """Amplitude order after the CNOTs, and the sign of Z_q for every basis state (qubit 0 = leftmost bit)."""
    bits = (torch.arange(2 ** n)[:, None] >> torch.arange(n - 1, -1, -1)) & 1
    after = bits.clone()
    for control, target in cnot_pairs(n, entangler):
        after[:, target] ^= after[:, control]
    destination = (after << torch.arange(n - 1, -1, -1)).sum(-1)
    return torch.argsort(destination), 1 - 2 * bits


def simulate(angles, weights, order, signs, rot_order="rz_ry", memory_axis="RX", reupload=False, final_rotation=False,
             read_x=False):
    """angles (B, G, 2n or 3n) = [x, h, extra] for G circuits, weights (L, G, n, 2) -> <Z> of every qubit, (B, G, n);
    read_x adds <X> of every qubit, (B, G, 2n). With final_rotation the last row of weights is the final RZ, RY."""
    n = weights.shape[2]
    x, h = angles[..., :n], angles[..., n:2 * n]
    encode = {"RX": _rx, "RY": _ry}[memory_axis](h) @ _ry(x)
    if angles.shape[-1] == 3 * n:
        encode = _rz(angles[..., 2 * n:]) @ encode
    last = len(weights) - 1
    psi = None
    for layer, w in enumerate(weights):
        final = final_rotation and layer == last
        if final:
            m = _ry(w[..., 0]) @ _rz(w[..., 1])
        elif rot_order == "rx_ry":
            m = _ry(w[..., 1]) @ _rx(w[..., 0])
        else:
            ry, rz = _ry(w[..., 0]), _rz(w[..., 1])
            m = ry @ rz if rot_order == "rz_ry" else rz @ ry
        if layer == 0 or (reupload and not final):
            m = m @ encode                                              # (B, G, n, 2, 2)
        else:
            m = m.expand(x.shape[0], *m.shape)
        if psi is None:                                                 # product state from |0...0>
            psi = m[:, :, 0, :, 0]
            for q in range(1, n):
                psi = (psi[..., None] * m[:, :, q, None, :, 0]).flatten(-2)
        else:
            for q in range(n):
                psi = psi.reshape(*x.shape[:2], 2 ** q, 2, -1)
                psi = torch.einsum("bgij,bgajc->bgaic", m[:, :, q], psi)
            psi = psi.reshape(*x.shape[:2], -1)
        if not final:
            psi = psi[..., order]
    z = (psi.real ** 2 + psi.imag ** 2) @ signs.to(x.dtype)
    if not read_x:
        return z
    out_x = []
    for q in range(n):                                                  # <X_q> = 2 Re sum conj(a0) a1
        a = psi.reshape(*x.shape[:2], 2 ** q, 2, -1)
        a0, a1 = a[..., 0, :], a[..., 1, :]
        out_x.append(2 * (a0.real * a1.real + a0.imag * a1.imag).sum((-1, -2)))
    return torch.cat([z, torch.stack(out_x, -1)], -1)


class StatevectorVQC(nn.Module):
    """One gate circuit; drop-in for circuits.make_vqc_layer. QLSTMCell runs its four gates together with run_all."""

    def __init__(self, n_qubits, n_layers, encoding="paper", init_std=0.1, readout="all", rot_order="ry_rz",
                 memory_axis="RY", entangler="chain", reupload=False, extra_angle="none", final_rotation=False):
        super().__init__()
        if encoding != "paper":
            raise ValueError("simulator='statevector' needs encoding='paper'")
        self.readout, self.options = readout, dict(
            rot_order=rot_order, memory_axis=memory_axis, reupload=reupload, final_rotation=final_rotation,
            read_x=readout == "zx")
        self.weights = nn.Parameter(nn.init.normal_(torch.empty(n_layers + final_rotation, n_qubits, 2), std=init_std))
        order, signs = _tables(n_qubits, entangler)
        self.register_buffer("order", order, persistent=False)
        self.register_buffer("signs", signs, persistent=False)

    @staticmethod
    def run_all(vqcs, inputs):
        """Outputs of several circuits (same options, different weights), each with its own (B, 2n) input."""
        v = vqcs[0]
        out = simulate(torch.stack(inputs, 1), torch.stack([q.weights for q in vqcs], 1), v.order, v.signs, **v.options)
        return (out[..., :1] if v.readout == "qubit0" else out).unbind(1)

    def forward(self, inputs):
        return self.run_all([self], [inputs])[0]
