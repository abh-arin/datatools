!pip install qiskit qiskit-aer matplotlib -q

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit.visualization import plot_histogram
import matplotlib.pyplot as plt


def deutsch_jozsa(n, function_type):
    qc = QuantumCircuit(n + 1, n)
    qc.x(n)

    for i in range(n + 1):
        qc.h(i)

    qc.barrier()

    if function_type == "balanced":
        for i in range(n):
            qc.cx(i, n)

    qc.barrier()

    for i in range(n):
        qc.h(i)

    qc.measure(range(n), range(n))

    simulator = AerSimulator()
    compiled = transpile(qc, simulator)
    result = simulator.run(compiled, shots=1024).result()
    counts = result.get_counts()

    if "0" * n in counts:
        print("Constant")
    else:
        print("Balanced")

    print(counts)
    print(qc)
    plot_histogram(counts)
    plt.show()


deutsch_jozsa(3, "constant")
deutsch_jozsa(3, "balanced")
