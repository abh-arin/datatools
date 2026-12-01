!pip install -q qiskit qiskit-machine-learning scikit-learn matplotlib
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel

X,y = make_classification(n_samples=200,n_features=2,n_informative=2,n_redundant=0,n_classes=2,random_state=42)
plt.scatter(X[:,0],X[:,1],c=y)
plt.show()
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
feature_map = ZZFeatureMap(2,reps=2,entanglement='linear')
print(feature_map.draw())
kernel = FidelityQuantumKernel(feature_map=feature_map)
K_train = kernel.evaluate(x_vec=X_train)
K_test = kernel.evaluate(x_vec=X_test,y_vec=X_train)
plt.imshow(K_train,cmap='viridis')
plt.colorbar()
plt.show()
model = SVC(kernel='precomputed',C=1.0)
model.fit(K_train,y_train)
pred = model.predict(K_test)
print('Accuracy:',accuracy_score(y_test,pred))
print(classification_report(y_test,pred))
ConfusionMatrixDisplay.from_predictions(y_test,pred)
plt.show()
