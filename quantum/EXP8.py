!pip install -q qiskit qiskit-machine-learning scikit-learn matplotlib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit_machine_learning.algorithms import VQC
from qiskit_machine_learning.optimizers import COBYLA
from qiskit.primitives import StatevectorSampler

X,y = fetch_openml('mnist_784',version=1,as_frame=False,return_X_y=True)
y = y.astype(int)
mask = (y==0)|(y==1)
X,y = X[mask],y[mask]
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
pca = PCA(n_components=4)
train = pca.fit_transform(X_train)
test = pca.transform(X_test)
scaler = MinMaxScaler()
train = scaler.fit_transform(train)[:200]
test = scaler.transform(test)[:50]
y_train,y_test = y_train[:200],y_test[:50]
feature_map = ZZFeatureMap(4,reps=2,entanglement='linear')
ansatz = RealAmplitudes(4,reps=2,entanglement='linear')
model = VQC(feature_map=feature_map,ansatz=ansatz,optimizer=COBYLA(maxiter=50),sampler=StatevectorSampler())
model.fit(train,y_train)
pred = model.predict(test)
print('Accuracy:',accuracy_score(y_test,pred))
print(classification_report(y_test,pred))
ConfusionMatrixDisplay.from_predictions(y_test,pred)
plt.show()
for i in range(10):
    plt.subplot(2,5,i+1)
    plt.imshow(X_test[i].reshape(28,28),cmap='gray')
    plt.title(f'{y_test[i]} / {pred[i]}')
    plt.axis('off')
plt.tight_layout()
plt.show()
