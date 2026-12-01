!pip install -q qiskit qiskit-aer matplotlib numpy
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit.visualization import plot_histogram
import matplotlib.pyplot as plt
import numpy as np

def qft(qc,n):
    for i in range(n):
        qc.h(i)
        for j in range(i+1,n):
            qc.cp(np.pi/2**(j-i),j,i)
    return qc

def iqft(qc,n):
    for i in reversed(range(n)):
        for j in reversed(range(i+1,n)):
            qc.cp(-np.pi/2**(j-i),j,i)
        qc.h(i)
    return qc

n = 3
simulator = AerSimulator()
for inverse in [False,True]:
    qc = QuantumCircuit(n,n)
    qc.x(0)
    qft(qc,n)
    if inverse:
        iqft(qc,n)
    qc.measure(range(n),range(n))
    counts = simulator.run(transpile(qc,simulator),shots=1024).result().get_counts()
    print(qc)
    print(counts)
    plot_histogram(counts)
    plt.show()
