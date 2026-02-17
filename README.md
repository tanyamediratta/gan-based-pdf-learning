# Learning Probability Density Function using GAN

## Roll Number
102303077

## Dataset
India Air Quality Dataset (NO₂ values used as feature)

## Transformation

a_r = 1.0  
b_r = 0.9  

z = x + sin(0.9x)

The transformation introduces nonlinear distortion to the original NO₂ distribution.

---

## Objective

To learn the unknown probability density function of the transformed variable z using a Generative Adversarial Network trained purely on samples.

No parametric assumptions were made.

---

## GAN Architecture

Generator:
- Linear(1 → 64)
- LeakyReLU
- Linear(64 → 64)
- LeakyReLU
- Linear(64 → 1)

Discriminator:
- Linear(1 → 64)
- LeakyReLU
- Linear(64 → 64)
- LeakyReLU
- Linear(64 → 1)
- Sigmoid

Loss Function: Binary Cross Entropy  
Optimizer: Adam  
Epochs: 3000  
Batch Size: 256  

---

## Training Behaviour

![Training Loss](images/training_loss.png)

The losses stabilised without oscillatory divergence, indicating balanced adversarial learning.

---

## PDF Approximation

![PDF Estimate](images/pdf_estimate.png)

The KDE curve of generated samples closely follows the real distribution, demonstrating effective density learning.

---

## Observations

- The generator successfully captured the overall structure of the transformed distribution.
- No mode collapse was observed.
- Training remained stable throughout epochs.
- Generated samples exhibit similar spread and density as real data.

---
