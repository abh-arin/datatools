!pip install -q cirq numpy scipy matplotlib
import cirq
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

qubit = cirq.GridQubit(0,0)
simulator = cirq.Simulator()
def cost(params):
    circuit = cirq.Circuit(cirq.rx(params[0]).on(qubit))
    state = simulator.simulate(circuit).final_state_vector
    return float(abs(state[0])**2 - abs(state[1])**2)

initial = [np.random.uniform(0,2*np.pi)]
angles = [initial[0]]
losses = [cost(initial)]
def callback(x):
    angles.append(x[0])
    losses.append(cost(x))

result = minimize(cost,initial,method='COBYLA',callback=callback)
print('Optimized angle:',result.x[0] % (2*np.pi))
print('Minimum cost:',result.fun)
print('Expected angle:',np.pi)
plt.subplot(1,2,1)
plt.plot(losses)
plt.title('Cost history')
plt.subplot(1,2,2)
plt.plot(angles)
plt.title('Angle history')
plt.tight_layout()
plt.show()
