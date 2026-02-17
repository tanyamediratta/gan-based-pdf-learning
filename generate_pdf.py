import numpy as np
import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from sklearn.preprocessing import StandardScaler

a_r = 1.0
b_r = 0.9

data = pd.read_csv("data/india_air_quality.csv", encoding="latin1", low_memory=False)
data.columns = data.columns.str.strip()

x = pd.to_numeric(data["no2"], errors="coerce")
x = x.dropna().values

z = x + np.sin(b_r * x)
z = z.reshape(-1, 1)

scaler = StandardScaler()
z_scaled = scaler.fit_transform(z)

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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
G = Generator().to(device)
G.load_state_dict(torch.load("generator.pth", map_location=device))
G.eval()

noise = torch.randn(10000, 1).to(device)
generated = G(noise).detach().cpu().numpy()
generated = scaler.inverse_transform(generated).flatten()

real = z.flatten()

kde_real = gaussian_kde(real)
kde_fake = gaussian_kde(generated)

x_axis = np.linspace(min(real.min(), generated.min()),
                     max(real.max(), generated.max()), 500)

plt.figure(figsize=(8,5))
plt.plot(x_axis, kde_real(x_axis), label="Real Distribution")
plt.plot(x_axis, kde_fake(x_axis), label="Generated Distribution")
plt.xlabel("z")
plt.ylabel("Density")
plt.title("PDF Approximation from GAN Samples")
plt.legend()
plt.tight_layout()
plt.savefig("images/pdf_estimate.png")
plt.close()
