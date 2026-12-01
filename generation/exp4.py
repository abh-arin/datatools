import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

device = 'cuda' if torch.cuda.is_available() else 'cpu'
train = datasets.MNIST('./data', train=True, download=True, transform=transforms.ToTensor())
test = datasets.MNIST('./data', train=False, download=True, transform=transforms.ToTensor())
train_loader = DataLoader(train, batch_size=64, shuffle=True)
test_loader = DataLoader(test, batch_size=64)

images, labels = next(iter(train_loader))
plt.figure(figsize=(10, 4))
for i in range(10):
    plt.subplot(2, 5, i+1)
    plt.imshow(images[i].squeeze(), cmap='gray')
    plt.title(str(labels[i].item()))
    plt.axis('off')
plt.show()

class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 400)
        self.fc_mu = nn.Linear(400, 20)
        self.fc_logvar = nn.Linear(400, 20)
        self.fc3 = nn.Linear(20, 400)
        self.fc4 = nn.Linear(400, 784)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        std = torch.exp(0.5 * logvar)
        z = mu + torch.randn_like(std) * std
        reconstruction = torch.sigmoid(self.fc4(torch.relu(self.fc3(z))))
        return reconstruction, mu, logvar

model = VAE().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(10):
    model.train()
    total_loss = 0
    for images, _ in train_loader:
        x = images.view(-1, 784).to(device)
        reconstruction, mu, logvar = model(x)
        bce = nn.functional.binary_cross_entropy(reconstruction, x, reduction='sum')
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        loss = bce + kl
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print('Epoch:', epoch+1, 'Loss:', total_loss / len(train_loader))

model.eval()
images, labels = next(iter(test_loader))
with torch.no_grad():
    reconstruction, _, _ = model(images.view(-1, 784).to(device))
reconstruction = reconstruction.cpu().view(-1, 28, 28)
plt.figure(figsize=(12, 4))
for i in range(10):
    plt.subplot(2, 10, i+1)
    plt.imshow(images[i].squeeze(), cmap='gray')
    plt.axis('off')
    plt.subplot(2, 10, i+11)
    plt.imshow(reconstruction[i], cmap='gray')
    plt.axis('off')
plt.tight_layout()
plt.show()
