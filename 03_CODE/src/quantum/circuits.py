"""Variational quantum circuit (VQC) used by every QLSTM gate.

Layout (n qubits, L layers):
    encoding : RY(angle_i) on qubit i   ("paper": RY(x_i) then RY(h_i), or RX(h_i) if memory_axis="RX")
    ansatz   : L x [ RY(w_li0), RZ(w_li1) on every qubit ; CNOT chain 0-1, 1-2, ... ]
               (RZ before RY if rot_order="rz_ry": an RZ only matters if a rotation follows it;
                rot_order="rx_ry": RX(w_li0), RY(w_li1), the QRNN listing of the handout)
    entangler: "chain" -> CNOTs 0-1, 1-2, ... (handout) ; "ring" -> ..., 1-2, 0-1 (reversed order), then last-0
    readout  : "all" -> <Z_i> on every qubit, n values in [-1, 1] ; "qubit0" -> <Z_0> only (handout) ;
               "zx" -> <Z_i> on every qubit, then <X_i> on every qubit (2n values)
    extra_angle    : not "none" -> a third input angle per qubit, RZ(angle_{2n+i}), after the encoding of x and h
    final_rotation : one more trainable RZ, RY on every qubit after the last CNOTs (one more row of weights)
"""
import math

import pennylane as qml
from torch import nn


def n_input_angles(n_qubits: int, encoding: str, extra_angle: str = "none") -> int:
    """Number of classical inputs the circuit expects."""
    return (2 + (extra_angle != "none")) * n_qubits if encoding == "paper" else n_qubits


def cnot_pairs(n_qubits: int, entangler: str) -> list:
    """(control, target) pairs of one layer, in the order they are applied."""
    chain = [(i, i + 1) for i in range(n_qubits - 1)]
    if entangler == "chain":
        return chain
    if entangler == "ring":
        if n_qubits < 3:
            raise ValueError("entangler='ring' needs at least 3 qubits")
        return chain[::-1] + [(n_qubits - 1, 0)]
    raise ValueError(f"unknown entangler {entangler!r}")


def build_circuit(n_qubits, n_layers, encoding="concat_linear",
                  device="default.qubit", diff_method="backprop",
                  readout="all", rot_order="ry_rz", memory_axis="RY", entangler="chain", reupload=False,
                  extra_angle="none", final_rotation=False):
    """Return the QNode (inputs, weights) -> list of <Z_i>."""
    if extra_angle != "none" and encoding != "paper":
        raise ValueError("extra_angle needs the paper encoding")
    if readout not in ("all", "qubit0", "zx"):
        raise ValueError(f"unknown readout {readout!r}")
    if rot_order not in ("ry_rz", "rz_ry", "rx_ry"):
        raise ValueError(f"unknown rot_order {rot_order!r}")
    if memory_axis not in ("RY", "RX"):
        raise ValueError(f"unknown memory_axis {memory_axis!r}")
    if memory_axis == "RX" and encoding != "paper":
        raise ValueError("memory_axis='RX' needs the paper encoding (h is not encoded separately otherwise)")
    pairs = cnot_pairs(n_qubits, entangler)
    measured = (0,) if readout == "qubit0" else range(n_qubits)
    memory_gate = {"RY": qml.RY, "RX": qml.RX}[memory_axis]
    dev = qml.device(device, wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(inputs, weights):
        for layer in range(n_layers):
            if layer == 0 or reupload:                       # reupload: encode the same input before every layer
                for i in range(n_qubits):
                    qml.RY(inputs[..., i], wires=i)
                if encoding == "paper":
                    for i in range(n_qubits):
                        memory_gate(inputs[..., n_qubits + i], wires=i)
                if extra_angle != "none":
                    for i in range(n_qubits):
                        qml.RZ(inputs[..., 2 * n_qubits + i], wires=i)
            for i in range(n_qubits):
                if rot_order == "rx_ry":
                    qml.RX(weights[layer, i, 0], wires=i)
                    qml.RY(weights[layer, i, 1], wires=i)
                    continue
                if rot_order == "rz_ry":
                    qml.RZ(weights[layer, i, 1], wires=i)
                qml.RY(weights[layer, i, 0], wires=i)
                if rot_order == "ry_rz":
                    qml.RZ(weights[layer, i, 1], wires=i)
            for pair in pairs:
                qml.CNOT(wires=pair)
        if final_rotation:
            for i in range(n_qubits):
                qml.RZ(weights[n_layers, i, 1], wires=i)
                qml.RY(weights[n_layers, i, 0], wires=i)
        out = [qml.expval(qml.PauliZ(i)) for i in measured]
        return out + [qml.expval(qml.PauliX(i)) for i in measured] if readout == "zx" else out

    return circuit


def make_vqc_layer(n_qubits, n_layers, encoding="concat_linear",
                   device="default.qubit", diff_method="backprop", init_std=0.1, **options):
    """Wrap the circuit as a torch layer: (B, n_inputs) -> (B, n_qubits), or (B, 1) for "qubit0", (B, 2n) for "zx"."""
    circuit = build_circuit(n_qubits, n_layers, encoding, device, diff_method, **options)
    shapes = {"weights": (n_layers + options.get("final_rotation", False), n_qubits, 2)}
    init = {"weights": lambda t: nn.init.normal_(t, std=init_std)}
    return qml.qnn.TorchLayer(circuit, shapes, init_method=init)


def circuit_stats(n_qubits, n_layers, encoding="concat_linear", **options) -> dict:
    """Depth and gate counts of one gate circuit (analytic + PennyLane specs)."""
    import torch
    circuit = build_circuit(n_qubits, n_layers, encoding, **options)
    rows = n_layers + options.get("final_rotation", False)
    specs = qml.specs(circuit, level="device")(
        torch.zeros(n_input_angles(n_qubits, encoding, options.get("extra_angle", "none"))), torch.zeros(rows, n_qubits, 2))
    res = specs["resources"]
    return {"depth": res.depth, "num_gates": res.num_gates,
            "gate_types": dict(res.gate_types), "n_params": rows * n_qubits * 2}
