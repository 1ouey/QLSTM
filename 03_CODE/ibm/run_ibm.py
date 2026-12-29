"""Trained 4-qubit QLSTM on a (simulated or real) IBM quantum computer.  Needs also: pip install -r ibm/requirements.txt

python ibm/run_ibm.py check                              exact comparison of the circuit with our simulator
python ibm/run_ibm.py A --backend fake_fez               A: every time step alone, memory from the exact simulator, one job
python ibm/run_ibm.py B --backend fake_fez               B: whole recordings, memory from the (simulated) computer, one job per step
   --backend ideal | fake_<name> (noise of a real computer, on this laptop) | ibm_<name> (REAL computer, needs --real)
   --fast (simulation only) = the 4 lines one by one, exact noise and then random shots; the noise of the simulator has no effect between lines
   --recordings 2 = small test. Results: results/ibm/<part>_<backend>_<recordings>.npz. A stopped real run continues with the same command.
The IBM key is never written here: it is read from the account saved on this computer under the name "qlstm".

One circuit holds the four gate circuits (i, f, o, c) side by side on 4 separate lines of 4 neighbouring qubits = 16 values of <Z> at once.
Every job also measures |0...0> and |1...1>, to correct the reading errors of each qubit.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, generate_preset_pass_manager
from qiskit.circuit import ParameterVector

OUT = Path(__file__).resolve().parent.parent / "results/ibm"
D = np.load(OUT / "input.npz")
W, SHOTS = D["weights"].astype(float), 1024                       # W: (4 circuits, 3 layers, 4 qubits, [RY, RZ])


def sigmoid(v):
    return 1 / (1 + np.exp(-v))


def ry(t):
    return np.array([[np.cos(t / 2), -np.sin(t / 2)], [np.sin(t / 2), np.cos(t / 2)]]) + 0j


def rx(t):
    return np.array([[np.cos(t / 2), -1j * np.sin(t / 2)], [-1j * np.sin(t / 2), np.cos(t / 2)]])


def rz(t):
    return np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)])


def euler(m):
    """Angles (theta, phi, lambda) of Qiskit's U gate for a 2x2 matrix."""
    a = np.angle(m[0, 0])
    return 2 * np.arctan2(abs(m[1, 0]), abs(m[0, 0])), np.angle(m[1, 0]) - a, np.angle(-m[0, 1]) - a


def first_angles(x, h):
    """48 numbers for one time step: encoding RY(x) RX(h) and the first RZ, RY of every qubit, merged into one U gate."""
    a = np.arctan(np.concatenate([x, h]).astype(float))
    return np.ravel([euler(ry(W[g, 0, q, 0]) @ rz(W[g, 0, q, 1]) @ rx(a[4 + q]) @ ry(a[q])) for g in range(4) for q in range(4)])


def circuit(measure=True, lines=range(4)):
    p, qc = ParameterVector("a", 48), QuantumCircuit(4 * len(lines))
    for layer in range(3):
        for j, g in enumerate(lines):
            for q in range(4):
                k = 4 * g + q
                qc.u(*(p[3 * k:3 * k + 3] if layer == 0 else euler(ry(W[g, layer, q, 0]) @ rz(W[g, layer, q, 1]))), 4 * j + q)
            if layer < 2:
                for q in range(3):
                    qc.cx(4 * j + q, 4 * j + q + 1)
    if measure:
        qc.measure_all()
    return qc


def reference(ones, n=16):
    qc = QuantumCircuit(n)
    if ones:
        qc.x(range(n))
    qc.measure_all()
    return qc


def choose_qubits(backend, avoid=()):
    """4 lines of 4 neighbouring qubits with the smallest calibrated error, no two lines touching each other."""
    t = backend.target
    two = next(g for g in ("cz", "ecr", "cx") if g in t.operation_names)
    err, near = {}, {q: set() for q in range(t.num_qubits)}
    for (a, b), prop in t[two].items():
        err[a, b] = err[b, a] = min(err.get((a, b), 1), prop.error if prop and prop.error is not None else 1)
        near[a].add(b)
        near[b].add(a)
    read = {q: t["measure"][q,].error if t["measure"][q,].error is not None else 1 for q in near}
    lines = [(a, b, c, d) for a in near for b in near[a] for c in near[b] - {a} for d in near[c] - {a, b}
             if not {a, b, c, d} & set(avoid)]
    cost = {p: 2 * sum(err[p[i], p[i + 1]] for i in range(3)) + sum(read[q] for q in p) for p in lines}
    chosen, blocked = [], set()
    for p in sorted(lines, key=cost.get):
        if not blocked & set(p):
            chosen.append(p)
            blocked |= set(p).union(*(near[q] for q in p))
            if len(chosen) == 4:
                break
    assert len(chosen) == 4, "not enough separate lines"
    return [q for p in chosen for q in p], [round(cost[p], 4) for p in chosen]


def get_backend(name, real):
    """backend, service (None if everything runs on this laptop)."""
    from qiskit_aer import AerSimulator
    if name == "ideal":
        from qiskit_ibm_runtime.fake_provider import FakeFez
        f = FakeFez()
        return AerSimulator(method="matrix_product_state", n_qubits=f.num_qubits, coupling_map=f.coupling_map, basis_gates=["cz", "rz", "sx", "x", "id"]), None
    if name.startswith("fake_"):
        from qiskit_ibm_runtime import fake_provider
        return AerSimulator.from_backend(getattr(fake_provider, "Fake" + name[5:].capitalize())(), method="matrix_product_state"), None
    if not real:
        raise SystemExit("This is a real computer and uses the free minutes: add --real")
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService(name="qlstm")
    return service.backend(name), service


class Computer:
    def __init__(self, name, real, folder, fast=False, avoid=(), qubits_from=None):
        from qiskit_ibm_runtime import SamplerV2
        self.backend, self.service = get_backend(name, real)
        self.folder, self.seconds = folder, 0.0
        folder.mkdir(parents=True, exist_ok=True)
        saved = folder / "qubits.json"
        if qubits_from and not saved.exists():
            saved.write_text((OUT / qubits_from / "qubits.json").read_text())
        if saved.exists():                                         # a continued run keeps its qubits
            self.qubits, cost = json.loads(saved.read_text())
        else:
            if name == "ideal":
                from qiskit_ibm_runtime.fake_provider import FakeFez
                self.qubits, cost = choose_qubits(FakeFez())
            else:
                self.qubits, cost = choose_qubits(self.backend, avoid)
            saved.write_text(json.dumps([self.qubits, cost]))
        pm = generate_preset_pass_manager(optimization_level=1, backend=self.backend, initial_layout=self.qubits, seed_transpiler=0)
        self.circuits = [pm.run(c) for c in (circuit(), reference(False), reference(True))]
        ops = self.circuits[0].count_ops()
        assert ops.get("cz", 0) + ops.get("ecr", 0) + ops.get("cx", 0) == 24 and "swap" not in ops, ops
        print("qubits", self.qubits, "expected error per line", cost, "| gates", dict(ops), "| depth", self.circuits[0].depth(), flush=True)
        self.order = [p.name for p in self.circuits[0].parameters]
        self.sampler = SamplerV2(mode=self.backend)
        self.fast = []
        if fast:
            assert not self.service, "--fast is for simulations"
            for g in range(4):
                pm = generate_preset_pass_manager(optimization_level=1, backend=self.backend, initial_layout=self.qubits[4 * g:4 * g + 4],
                                                  seed_transpiler=0)
                self.fast.append([pm.run(c) for c in (circuit(lines=[g]), reference(False, 4), reference(True, 4))])
        if self.service:
            self.sampler.options.dynamical_decoupling.enable = True
            self.sampler.options.dynamical_decoupling.sequence_type = "XpXm"
            self.sampler.options.max_execution_time = 240

    def run(self, x, h, label):
        """<Z> of every circuit for the inputs x, h (N, 4): raw and corrected for reading errors, both (N, 4, 4)."""
        values = np.array([first_angles(a, b) for a, b in zip(x, h)])
        if self.fast:
            return self.correct(*self.run_lines(values))
        values = values[:, [int(n[2:-1]) for n in self.order]]
        idfile = self.folder / f"{label}.job"
        if self.service and idfile.exists():
            job = self.service.job(idfile.read_text())
        else:
            job = self.sampler.run([(self.circuits[0], values), self.circuits[1], self.circuits[2]], shots=SHOTS)
            if self.service:
                idfile.write_text(job.job_id())
        r = job.result()
        z, zero, one = (1 - 2 * self.ones(r[k].data.meas) for k in range(3))
        if self.service:
            self.seconds += job.usage()
        return self.correct(z, zero, one)

    def run_lines(self, values):
        found = []
        for c, zero, one in self.fast:
            todo = [c.assign_parameters({p: v[p.index] for p in c.parameters}) for v in values] + [zero, one]
            counts = self.backend.run(todo, shots=SHOTS, method="density_matrix").result().get_counts()
            found.append([[1 - 2 * sum(m for k, m in d.items() if k[3 - q] == "1") / SHOTS for q in range(4)] for d in counts])
        z = np.concatenate(found, 1)                                # (N + 2, 16)
        return z[:-2], z[-2], z[-1]

    @staticmethod
    def correct(z, zero, one):
        a, b = (zero - one) / 2, (zero + one) / 2
        return z.reshape(-1, 4, 4), np.clip((z - b) / a, -1, 1).reshape(-1, 4, 4), np.stack([(1 - zero) / 2, (1 + one) / 2])

    @staticmethod
    def ones(bits):
        """Share of 1 for every qubit, qubit 0 first."""
        v = np.unpackbits(bits.array, axis=-1)[..., ::-1]          # last byte holds qubits 0 to 7
        return v[..., :16].mean(-2)


def step(z, mem):
    """Classical part of the QLSTM: the four measured vectors -> new h and c."""
    i, f, o = (sigmoid(D["scale"][k] * z[:, k] + D["bias"][k]) for k in range(3))
    mem = f * mem + i * np.tanh(z[:, 3])
    return o * np.tanh(mem), mem


def unroll(z):
    h = mem = np.zeros((len(z), 4))
    hs = [h]
    for t in range(z.shape[1]):
        h, mem = step(z[:, t], mem)
        hs.append(h)
    return np.stack(hs, 1)


def predict(h):
    return (h @ D["head_w"].T + D["head_b"]).argmax(1)


def check():
    from qiskit.quantum_info import SparsePauliOp, Statevector
    ops = [SparsePauliOp.from_sparse_list([("Z", [q], 1)], 16) for q in range(16)]
    worst = 0
    for n, t in ((0, 0), (3, 5), (11, 15)):
        psi = Statevector(circuit(False).assign_parameters(first_angles(D["x"][n, t], D["h"][n, t])))
        z = np.array([psi.expectation_value(o).real for o in ops]).reshape(4, 4)
        worst = max(worst, abs(z - D["z"][n, t]).max())
    h = unroll(D["z"].astype(float))
    print(f"largest difference: circuit {worst:.1e}, memory {abs(h - D['h']).max():.1e}, same classes:", (predict(h[:, -1]) == D["logits"].argmax(1)).all())
    assert worst < 1e-5 and abs(h - D["h"]).max() < 1e-5


def main():
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["check", "A", "B"])
    p.add_argument("--backend", default="fake_fez")
    p.add_argument("--recordings", type=int, default=20)
    p.add_argument("--real", action="store_true")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--avoid", type=int, nargs="*", default=[], help="qubits not to use (found bad in the small test)")
    p.add_argument("--qubits-from", help="folder of an earlier run: same qubits")
    p.add_argument("--tag", default="", help="added to the name of the results")
    a = p.parse_args()
    if a.part == "check":
        return check()
    n, name = a.recordings, f"{a.part}_{a.backend}_{a.recordings}" + "_fast" * a.fast + a.tag
    x, exact, y = D["x"][:n], D["z"][:n], D["y"][:n]
    steps, pc = x.shape[1], Computer(a.backend, a.real, OUT / name, a.fast, a.avoid, a.qubits_from)
    if a.part == "A":
        raw, z, flips = pc.run(x.reshape(-1, 4), D["h"][:n, :-1].reshape(-1, 4), "all")
        raw, z = raw.reshape(n, steps, 4, 4), z.reshape(n, steps, 4, 4)
        h = unroll(z)
    else:
        h = mem = np.zeros((n, 4))
        raw, z, flips, hs = [], [], [], [h]
        for t in range(steps):
            r, v, e = pc.run(x[:, t], h, f"step{t:02d}")
            h, mem = step(v, mem)
            raw.append(r), z.append(v), flips.append(e), hs.append(h)
            print("step", t + 1, "of", steps, flush=True)
        raw, z, flips, h = np.stack(raw, 1), np.stack(z, 1), np.mean(flips, 0), np.stack(hs, 1)
    np.savez(OUT / f"{name}.npz", raw=raw, z=z, h=h, flips=flips, qubits=pc.qubits, seconds=pc.seconds, shots=SHOTS)
    report(a.part, raw, z, h, exact, y, flips, pc.seconds)


def report(part, raw, z, h, exact, y, flips, seconds):
    n = len(y)
    if part == "A":
        print(f"mean error of <Z>: raw {abs(raw - exact).mean():.4f}, corrected {abs(z - exact).mean():.4f}")
        print("corrected, by position in the line:", abs(z - exact).mean((0, 1, 2)).round(4))
    print("mean error of the memory h by step:", abs(h - D["h"][:n]).mean((0, 2))[1:].round(3))
    pred, sim = predict(h[:, -1]), D["logits"][:n].argmax(1)
    print(f"same class as the exact simulator: {(pred == sim).sum()} of {n} | right: {(pred == y).sum()} (exact simulator {(sim == y).sum()})")
    print(f"reading errors: 0 read as 1 {100 * flips[0].mean():.2f}%, 1 read as 0 {100 * flips[1].mean():.2f}% | quantum seconds used {seconds:.0f}")


if __name__ == "__main__":
    main()
