!pip install -q numpy scipy scikit-learn
import numpy as np
from scipy.optimize import minimize
from sklearn.svm import SVC
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA

print('Bell state')
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
CNOT = np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]])
state = CNOT @ np.kron(H, np.eye(2)) @ np.array([1,0,0,0])
print(state)
print(dict(zip(['00','01','10','11'], abs(state)**2)))

print('Constant and balanced functions')
for f in [lambda x: 0, lambda x: x[0] ^ x[1]]:
    outputs = [f((a,b)) for a in range(2) for b in range(2)]
    print(outputs, 'Constant' if len(set(outputs)) == 1 else 'Balanced')

print('QFT and inverse QFT')
state = np.array([0,1,0,0], dtype=complex)
N = len(state)
F = np.exp(2j*np.pi*np.outer(np.arange(N), np.arange(N))/N)/np.sqrt(N)
transformed = F @ state
print(np.round(transformed,3))
print(np.round(F.conj().T @ transformed,3))

print('Quantum variational algorithm')
def cost(x):
    theta = x[0]
    state = np.array([np.cos(theta/2), np.sin(theta/2)])
    return np.sum(abs(state - np.array([0,1]))**2)
result = minimize(cost, [0.5], method='BFGS')
print(result.x, result.fun)

print('Quantum kernel')
X = np.array([0.1,0.2,0.8,0.9])
y = np.array([0,0,1,1])
K = np.cos(np.pi*(X[:,None]-X[None,:])/2)**2
model = SVC(kernel='precomputed').fit(K,y)
print(K)
print(y, model.predict(K))

print('Quantum feature encoding')
X,y = load_digits(return_X_y=True)
mask = (y==0)|(y==1)
X,y = X[mask],y[mask]
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
pca = PCA(n_components=2)
X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)
scaler = MinMaxScaler(feature_range=(0,np.pi))
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
def encode(X):
    a,b = X.T
    return np.column_stack([np.cos(a/2),np.sin(a/2),np.cos(b),np.sin(b)])
model = LogisticRegression().fit(encode(X_train),y_train)
print('Accuracy:', model.score(encode(X_test),y_test))
