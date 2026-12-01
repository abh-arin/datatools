!pip install -q numpy
import numpy as np

I = np.array([[1, 0], [0, 1]])
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.array([[1, 0], [0, -1]])
H = (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]])

zero = np.array([1, 0])
one = np.array([0, 1])

print("X|0> =", X @ zero)
print("Y|0> =", Y @ zero)
print("Z|0> =", Z @ zero)
print("H|0> =", H @ zero)

state = H @ zero
p0 = abs(state[0])**2
p1 = abs(state[1])**2

print("Probability of 0:", p0)
print("Probability of 1:", p1)

print("X² = I:", np.allclose(X @ X, I))
print("Y² = I:", np.allclose(Y @ Y, I))
print("Z² = I:", np.allclose(Z @ Z, I))
print("H² = I:", np.allclose(H @ H, I))

results = np.random.choice([0, 1], size=1000, p=[p0, p1])

print("Number of zeros:", np.sum(results == 0))
print("Number of ones:", np.sum(results == 1))
