"""QLSTM cell: the four LSTM gates are computed by four separate VQCs.

i_t = sigmoid(VQC_i(x_t, h_{t-1}))     f_t = sigmoid(VQC_f(...))
o_t = sigmoid(VQC_o(...))              g_t = tanh   (VQC_c(...))
c_t = f_t * c_{t-1} + i_t * g_t        h_t = o_t * tanh(c_t)       (c_t updated classically)

encoding="paper"         : [x_t, h_{t-1}] are written as RY angles directly (needs
                           input_size == hidden_size == n_qubits, no classical layers).
encoding="concat_linear" : Linear([x_t, h_{t-1}] -> n_qubits) before the VQC and
                           Linear(n_qubits -> hidden) after it (Chen et al. 2022 style).

Options (each can be switched separately; "handout" -> "improved"):
    readout      "qubit0" -> "all"    : one value per memory slot instead of one number broadcast to all
    rot_order    "ry_rz"  -> "rz_ry"  : makes the RZ weights trainable at 1 layer
    memory_axis  "RY"     -> "RX"     : the circuit no longer sees only x + h
    gate_range   "fixed"  -> "learned": i, f, o gates become sigmoid(k * VQC + b), one k and b per gate,
                                        starting at k = 3, b = 1 (forget gate) or 0 (input, output gates)
    init_std     0.1      -> 1.0      : spread of the initial circuit weights
Design options tested on top of "improved":
    entangler    "chain" -> "ring"    : closes the CNOT loop, so every slot ends up seeing every feature
    gate_range   "learned" -> "linear": W * VQC + b after each of the four circuits (W is n x n) replaces k and b.
                                        W starts diagonal with the same values, so the model starts equal to "learned"
    angle_map    "none"  -> "arctan"  : encode arctan(x), arctan(h) (as Chen et al.), so large inputs cannot wrap around
    angle_scale  "fixed" -> "learned" : each angle is multiplied by a trainable factor (2n per circuit, starting at 1)

    reupload     False   -> True      : with n_layers >= 2, encode x and h again before every layer

simulator="pennylane" (reference), "formula" (exact closed form, 1 layer only, see formula.py) or
"statevector" (exact, any number of layers, see statevector.py).
"""
import torch
from torch import nn

from .circuits import build_circuit, make_vqc_layer
from .formula import FormulaVQC
from .statevector import StatevectorVQC

GATES = ("i", "f", "o", "c")
GATE_SCALE_INIT = 3.0
GATE_BIAS_INIT = {"i": 0.0, "f": 1.0, "o": 0.0}


class QLSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size, n_qubits=4, n_layers=1,
                 encoding="concat_linear", device="default.qubit", diff_method="backprop",
                 readout="all", rot_order="ry_rz", memory_axis="RY", gate_range="fixed", init_std=0.1, entangler="chain",
                 angle_map="none", angle_scale="fixed", reupload=False,
                 simulator="pennylane"):
        super().__init__()
        self.hidden_size, self.encoding = hidden_size, encoding
        if encoding == "paper":
            if not (input_size == hidden_size == n_qubits):
                raise ValueError("paper encoding needs input_size == hidden_size == n_qubits")
        elif encoding != "concat_linear":
            raise ValueError(f"unknown encoding {encoding!r}")
        elif readout != "all":
            raise ValueError("concat_linear needs readout='all'")
        if gate_range not in ("fixed", "learned", "linear"):
            raise ValueError(f"unknown gate_range {gate_range!r}")
        if gate_range == "linear" and (encoding != "paper" or readout != "all"):
            raise ValueError("gate_range='linear' needs encoding='paper' and readout='all'")
        self.gate_range = gate_range
        if angle_map not in ("none", "arctan"):
            raise ValueError(f"unknown angle_map {angle_map!r}")
        if angle_scale not in ("fixed", "learned"):
            raise ValueError(f"unknown angle_scale {angle_scale!r}")
        if encoding != "paper" and (angle_map, angle_scale) != ("none", "fixed"):
            raise ValueError("angle_map and angle_scale need encoding='paper'")
        self.simulator = simulator
        self.angle_map, self.angle_scale = angle_map, angle_scale
        if angle_scale == "learned":
            self.angle_weight = nn.ParameterDict({g: nn.Parameter(torch.ones(2 * n_qubits)) for g in GATES})
        options = dict(readout=readout, rot_order=rot_order, memory_axis=memory_axis, entangler=entangler)
        if reupload:
            options["reupload"] = True
        if simulator == "pennylane":
            def make():
                return make_vqc_layer(n_qubits, n_layers, encoding, device, diff_method, init_std, **options)
        elif simulator == "formula":
            build_circuit(n_qubits, n_layers, encoding, **options)      # same option checks as PennyLane

            def make():
                return FormulaVQC(n_qubits, n_layers, encoding, init_std, **options)
        elif simulator == "statevector":
            build_circuit(n_qubits, n_layers, encoding, **options)

            def make():
                return StatevectorVQC(n_qubits, n_layers, encoding, init_std, **options)
        else:
            raise ValueError(f"unknown simulator {simulator!r}")
        self.vqc = nn.ModuleDict({g: make() for g in GATES})
        if gate_range == "learned":
            self.scale = nn.ParameterDict({g: nn.Parameter(torch.tensor(GATE_SCALE_INIT)) for g in "ifo"})
            self.bias = nn.ParameterDict({g: nn.Parameter(torch.tensor(b)) for g, b in GATE_BIAS_INIT.items()})
        if gate_range == "linear":
            # skip_init: no random numbers drawn, so the classifier starts the same as without W (same seed)
            self.mix = nn.ModuleDict({g: nn.utils.skip_init(nn.Linear, n_qubits, hidden_size) for g in GATES})
            with torch.no_grad():
                for g in GATES:
                    self.mix[g].weight.copy_(torch.eye(n_qubits) * (1.0 if g == "c" else GATE_SCALE_INIT))
                    self.mix[g].bias.fill_(GATE_BIAS_INIT.get(g, 0.0))
        if encoding == "concat_linear":
            self.pre = nn.ModuleDict({g: nn.Linear(input_size + hidden_size, n_qubits) for g in GATES})
            self.post = nn.ModuleDict({g: nn.Linear(n_qubits, hidden_size) for g in GATES})

    def _angles(self, g, z):
        if self.angle_map == "arctan":
            z = torch.atan(z)
        return z * self.angle_weight[g] if self.angle_scale == "learned" else z

    def _gate(self, g, z, raw=None):
        """Circuit g and its classical post-processing; raw = circuit outputs if already computed."""
        if self.encoding == "paper":
            v = self.vqc[g](self._angles(g, z)) if raw is None else raw[g]
            return self.mix[g](v) if self.gate_range == "linear" else v
        return self.post[g](self.vqc[g](self.pre[g](z)))

    def _open(self, g, z, raw=None):
        """Gate value in (0, 1) for g in i, f, o."""
        v = self._gate(g, z, raw)
        if self.gate_range == "learned":
            v = self.scale[g] * v + self.bias[g]
        return torch.sigmoid(v)

    def forward(self, x, state):
        h, c = state
        z = torch.cat([x, h], dim=-1)
        raw = None
        if self.simulator == "statevector":                  # the four circuits in one batch
            raw = dict(zip(GATES, StatevectorVQC.run_all([self.vqc[g] for g in GATES],
                                                         [self._angles(g, z) for g in GATES])))
        i = self._open("i", z, raw)
        f = self._open("f", z, raw)
        o = self._open("o", z, raw)
        g = torch.tanh(self._gate("c", z, raw))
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
