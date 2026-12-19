"""Variational quantum circuit (VQC) used by every QLSTM gate.

Layout (n qubits, L layers):
    encoding : RY(angle_i) on qubit i   ("paper": RY(x_i) then RY(h_i))
    ansatz   : L x [ RY(w_li0), RZ(w_li1) on every qubit ; CNOT chain 0-1, 1-2, ... ]
    readout  : <Z_i> on every qubit  -> n values in [-1, 1]
"""
import math

import pennylane as qml
from torch import nn


def n_input_angles(n_qubits: int, encoding: str) -> int:
    """Number of classical inputs the circuit expects."""
    return 2 * n_qubits if encoding == "paper" else n_qubits


def build_circuit(n_qubits, n_layers, encoding="concat_linear",
                  device="default.qubit", diff_method="backprop"):
    """Return the QNode (inputs, weights) -> list of <Z_i>."""
    dev = qml.device(device, wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(inputs, weights):
        for i in range(n_qubits):
            qml.RY(inputs[..., i], wires=i)
        if encoding == "paper":
            for i in range(n_qubits):
                qml.RY(inputs[..., n_qubits + i], wires=i)
        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RY(weights[layer, i, 0], wires=i)
                qml.RZ(weights[layer, i, 1], wires=i)
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit


def make_vqc_layer(n_qubits, n_layers, encoding="concat_linear",
                   device="default.qubit", diff_method="backprop", init_std=0.1):
    """Wrap the circuit as a torch layer: (B, n_inputs) -> (B, n_qubits)."""
    circuit = build_circuit(n_qubits, n_layers, encoding, device, diff_method)
    shapes = {"weights": (n_layers, n_qubits, 2)}
    init = {"weights": lambda t: nn.init.normal_(t, std=init_std)}
    return qml.qnn.TorchLayer(circuit, shapes, init_method=init)


def circuit_stats(n_qubits, n_layers, encoding="concat_linear") -> dict:
    """Depth and gate counts of one gate circuit (analytic + PennyLane specs)."""
    import torch
    circuit = build_circuit(n_qubits, n_layers, encoding)
    specs = qml.specs(circuit, level="device")(
        torch.zeros(n_input_angles(n_qubits, encoding)), torch.zeros(n_layers, n_qubits, 2))
    res = specs["resources"]
    return {"depth": res.depth, "num_gates": res.num_gates,
            "gate_types": dict(res.gate_types), "n_params": n_layers * n_qubits * 2}
