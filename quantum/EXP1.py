!pip install -q qiskit
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

qc0 = QuantumCircuit(1)
qc0.h(0)
print(qc0)
state0 = Statevector.from_instruction(qc0)
print(state0)
print(state0.probabilities_dict())

qc1 = QuantumCircuit(1)
qc1.x(0)
qc1.h(0)
print(qc1)
state1 = Statevector.from_instruction(qc1)
print(state1)
print(state1.probabilities_dict())
