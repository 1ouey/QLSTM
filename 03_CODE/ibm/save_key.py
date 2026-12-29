"""python ibm/save_key.py   -> asks for the IBM key (hidden) and saves it outside the project, in ~/.qiskit, under the name "qlstm".
Then shows the plan, the free time left and the computers. Runs no circuit. python ibm/save_key.py show = only show, without asking for the key."""
import sys
from getpass import getpass
from pathlib import Path

from qiskit_ibm_runtime import QiskitRuntimeService

if "show" not in sys.argv:
    key = getpass("Paste the IBM API key (nothing will appear), then Enter: ").strip()
    QiskitRuntimeService.save_account(token=key, channel="ibm_quantum_platform", name="qlstm", region="us-east",
                                      plans_preference=["open"], overwrite=True)
    (Path.home() / ".qiskit/qiskit-ibm.json").chmod(0o600)
    print("saved")
service = QiskitRuntimeService(name="qlstm")
print("plans:", [i.get("plan") for i in service.instances()])
use = service.usage()
print("time:", {k: v for k, v in use.items() if "second" in k})
for b in service.backends(simulator=False, operational=True):
    print(b.name, b.num_qubits, "qubits, waiting jobs:", b.status().pending_jobs)
