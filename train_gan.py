import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("data/india_air_quality.csv", encoding="latin1", low_memory=False)
data.columns = data.columns.str.strip()

x = pd.to_numeric(data["no2"], errors="coerce")
x = x.dropna().values

print("Number of samples:", len(x))

z = x + np.sin(0.9 * x)
z = z.reshape(-1, 1)

scaler = StandardScaler()
z_scaled = scaler.fit_transform(z)

z_tensor = torch.tensor(z_scaled, dtype=torch.float32)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(1, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.model(x)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(1, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)

G = Generator().to(device)
D = Discriminator().to(device)

criterion = nn.BCELoss()
g_optimizer = torch.optim.Adam(G.parameters(), lr=0.0003)
d_optimizer = torch.optim.Adam(D.parameters(), lr=0.0003)

epochs = 3000
batch_size = 256

g_losses = []
d_losses = []

for epoch in range(epochs):

    idx = np.random.randint(0, len(z_tensor), batch_size)
    real = z_tensor[idx].to(device)

    noise = torch.randn(batch_size, 1).to(device)
    fake = G(noise)

    real_labels = torch.ones(batch_size, 1).to(device)
    fake_labels = torch.zeros(batch_size, 1).to(device)

    d_loss_real = criterion(D(real), real_labels)
    d_loss_fake = criterion(D(fake.detach()), fake_labels)
    d_loss = d_loss_real + d_loss_fake

    d_optimizer.zero_grad()
    d_loss.backward()
    d_optimizer.step()

    noise = torch.randn(batch_size, 1).to(device)
    fake = G(noise)
    g_loss = criterion(D(fake), real_labels)

    g_optimizer.zero_grad()
    g_loss.backward()
    g_optimizer.step()

    g_losses.append(g_loss.item())
    d_losses.append(d_loss.item())

    if epoch % 500 == 0:
        print(f"Epoch {epoch} | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}")

torch.save(G.state_dict(), "generator.pth")

plt.figure(figsize=(8,5))
plt.plot(g_losses, label="Generator")
plt.plot(d_losses, label="Discriminator")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("GAN Training Behaviour")
plt.legend()
plt.tight_layout()
plt.savefig("images/training_loss.png")
plt.close()

print("Training completed successfully")
