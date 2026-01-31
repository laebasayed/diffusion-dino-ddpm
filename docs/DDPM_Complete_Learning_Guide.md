# Complete DDPM Learning Guide: From Zero to Interview Ready

## Table of Contents
1. [Python OOP Fundamentals](#1-python-oop-fundamentals)
2. [PyTorch Basics](#2-pytorch-basics)
3. [Neural Network Concepts](#3-neural-network-concepts)
4. [Diffusion Models Theory (DDPM)](#4-diffusion-models-theory-ddpm)
5. [DDIM (Faster Sampling)](#5-ddim-faster-sampling)
6. [Complete Implementation](#6-complete-implementation)
7. [SHAP Explainability](#7-shap-explainability)
8. [Interview Preparation](#8-interview-preparation)

---

# Video Resources (Watch at 1.5x speed)

| Topic | Video Link | Duration |
|-------|------------|----------|
| **Python OOP** | https://www.youtube.com/watch?v=ZDa-Z5JzLYM | Watch first 4 videos (~1hr) |
| **PyTorch Basics** | https://www.youtube.com/watch?v=ORMx45xqWkA | 25 min |
| **DDPM Explained** | https://www.youtube.com/watch?v=HoKDTa5jHvg | 33 min (BEST!) |
| **DDPM Math** | https://www.youtube.com/watch?v=344w5h24-h8 | 15 min |
| **DDIM** | https://www.youtube.com/watch?v=W-O7AZNzbzQ | 20 min |

---

# 1. Python OOP Fundamentals

## 1.1 What is a Class?

A **class** is a blueprint for creating objects. Think of it like a cookie cutter - the class defines the shape, and objects are the actual cookies.

```python
# Basic class example
class Dog:
    # Class attribute (shared by all dogs)
    species = "Canis familiaris"
    
    # Constructor - runs when you create a new Dog
    def __init__(self, name, age):
        # Instance attributes (unique to each dog)
        self.name = name  # 'self' refers to THIS specific dog
        self.age = age
    
    # Method (function inside a class)
    def bark(self):
        return f"{self.name} says Woof!"
    
    def get_info(self):
        return f"{self.name} is {self.age} years old"

# Creating objects (instances)
my_dog = Dog("Buddy", 3)
your_dog = Dog("Max", 5)

print(my_dog.bark())      # Output: Buddy says Woof!
print(your_dog.get_info()) # Output: Max is 5 years old
```

### Key Concepts Table:

| Term | Meaning | Example |
|------|---------|---------|
| `class` | Blueprint/template | `class Dog:` |
| `__init__` | Constructor, runs when object is created | Sets up initial values |
| `self` | Reference to current object instance | `self.name = name` |
| Attribute | Variable belonging to object | `self.age` |
| Method | Function belonging to class | `def bark(self):` |

## 1.2 Inheritance

**Inheritance** allows a child class to inherit properties from a parent class.

```python
# Parent class
class Animal:
    def __init__(self, name):
        self.name = name
    
    def speak(self):
        raise NotImplementedError("Subclass must implement this")

# Child class - inherits from Animal
class Cat(Animal):
    def __init__(self, name, color):
        super().__init__(name)  # Call parent's __init__
        self.color = color      # Add new attribute
    
    def speak(self):  # Override parent method
        return f"{self.name} says Meow!"

# Usage
kitty = Cat("Whiskers", "orange")
print(kitty.speak())  # Output: Whiskers says Meow!
print(kitty.name)     # Output: Whiskers (inherited)
print(kitty.color)    # Output: orange (new attribute)
```

### Why This Matters for PyTorch:

```python
import torch.nn as nn

# Your neural network MUST inherit from nn.Module
class MyNetwork(nn.Module):
    def __init__(self):
        super().__init__()  # MUST call parent's __init__
        # ... define layers here
    
    def forward(self, x):  # MUST implement this method
        # ... define how data flows through network
        return x
```

---

# 2. PyTorch Basics

## 2.1 What is PyTorch?

PyTorch is a deep learning library that provides:
- **Tensors**: Multi-dimensional arrays (like NumPy, but can run on GPU)
- **Autograd**: Automatic differentiation (computes gradients for you)
- **nn.Module**: Building blocks for neural networks

## 2.2 Tensors

```python
import torch

# Creating tensors
a = torch.tensor([1, 2, 3])           # 1D tensor (vector)
b = torch.tensor([[1, 2], [3, 4]])    # 2D tensor (matrix)
c = torch.zeros(3, 4)                  # 3x4 tensor of zeros
d = torch.randn(2, 3)                  # 2x3 tensor of random numbers (normal distribution)
e = torch.ones(5)                      # Tensor of ones

print(a.shape)  # torch.Size([3])
print(b.shape)  # torch.Size([2, 2])

# Operations
x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([4.0, 5.0, 6.0])

print(x + y)      # Element-wise addition: tensor([5., 7., 9.])
print(x * y)      # Element-wise multiplication: tensor([4., 10., 18.])
print(x @ y)      # Dot product: tensor(32.)
print(torch.sqrt(x))  # Square root: tensor([1., 1.4142, 1.7321])

# Reshaping
z = torch.randn(6)
print(z.view(2, 3))   # Reshape to 2x3
print(z.view(-1, 2))  # -1 means "infer this dimension" → 3x2
```

## 2.3 Device (CPU vs GPU)

```python
# Check if GPU is available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Move tensor to device
x = torch.randn(3, 3)
x = x.to(device)  # Now x is on GPU (if available)

# Create tensor directly on device
y = torch.randn(3, 3, device=device)
```

## 2.4 Autograd (Automatic Differentiation)

This is how PyTorch computes gradients automatically!

```python
# Create tensor with gradient tracking
x = torch.tensor([2.0, 3.0], requires_grad=True)

# Perform operations
y = x ** 2      # y = [4, 9]
z = y.sum()     # z = 13

# Compute gradients (dz/dx)
z.backward()

print(x.grad)   # tensor([4., 6.]) because d(x²)/dx = 2x
```

### How Gradients Work:

```
If z = x² + y² and x=2, y=3, then z = 4 + 9 = 13

∂z/∂x = 2x = 2(2) = 4
∂z/∂y = 2y = 2(3) = 6

PyTorch computes this automatically!
```

## 2.5 nn.Module - Building Neural Networks

```python
import torch
import torch.nn as nn

class SimpleNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()  # ALWAYS call this first!
        
        # Define layers
        self.layer1 = nn.Linear(input_size, hidden_size)   # Fully connected layer
        self.layer2 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()  # Activation function
    
    def forward(self, x):
        # Define how data flows through the network
        x = self.layer1(x)    # Linear transformation
        x = self.relu(x)      # Non-linearity
        x = self.layer2(x)    # Another linear transformation
        return x

# Create network
net = SimpleNetwork(input_size=10, hidden_size=32, output_size=2)

# Forward pass
input_data = torch.randn(5, 10)  # 5 samples, 10 features each
output = net(input_data)          # Calls forward() automatically
print(output.shape)               # torch.Size([5, 2])
```

### Common Layers:

| Layer | What it does | Example |
|-------|--------------|---------|
| `nn.Linear(in, out)` | y = Wx + b | `nn.Linear(10, 5)` |
| `nn.ReLU()` | max(0, x) | Adds non-linearity |
| `nn.Sigmoid()` | 1/(1+e^(-x)) | Outputs 0-1 |
| `nn.Sequential(...)` | Chain layers | See below |

```python
# Using nn.Sequential (shortcut for simple networks)
model = nn.Sequential(
    nn.Linear(10, 32),
    nn.ReLU(),
    nn.Linear(32, 16),
    nn.ReLU(),
    nn.Linear(16, 2)
)
```

## 2.6 Training Loop Components

```python
import torch
import torch.nn as nn
import torch.optim as optim

# 1. Create model
model = SimpleNetwork(10, 32, 2)

# 2. Define loss function
criterion = nn.MSELoss()  # Mean Squared Error

# 3. Define optimizer
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. Training loop
for epoch in range(100):
    # Forward pass
    inputs = torch.randn(32, 10)   # Batch of 32 samples
    targets = torch.randn(32, 2)   # Target values
    
    outputs = model(inputs)         # Predictions
    loss = criterion(outputs, targets)  # Compute loss
    
    # Backward pass
    optimizer.zero_grad()  # Clear old gradients (IMPORTANT!)
    loss.backward()        # Compute gradients
    optimizer.step()       # Update weights
    
    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
```

### Training Loop Explained:

```
1. Forward pass: Data → Model → Predictions
2. Compute loss: How wrong are the predictions?
3. zero_grad(): Clear gradients from previous step
4. backward(): Compute gradients (∂loss/∂weights)
5. step(): Update weights (weights = weights - lr × gradients)
```

---

# 3. Neural Network Concepts

## 3.1 What is a Neural Network?

A neural network is a function that maps inputs to outputs through layers of learned transformations.

```
Input → [Layer 1] → [Activation] → [Layer 2] → [Activation] → ... → Output
```

## 3.2 Linear Layer (Fully Connected)

```python
# nn.Linear(in_features, out_features)
layer = nn.Linear(10, 5)

# What it does:
# output = input @ W.T + b
# W is a 5x10 weight matrix
# b is a 5-dimensional bias vector
```

**Visualization:**

```
Input (10 features):  [x1, x2, x3, ..., x10]
                         ↓
                    Weight Matrix (5×10)
                         ↓
Output (5 features): [y1, y2, y3, y4, y5]

Each output yᵢ = Σ(wᵢⱼ × xⱼ) + bᵢ
```

## 3.3 Activation Functions

Without activations, stacking linear layers = one big linear layer!

```python
# ReLU: max(0, x)
# - If x > 0: output = x
# - If x ≤ 0: output = 0

# ReLU is most common because:
# 1. Simple and fast
# 2. Doesn't saturate for positive values
# 3. Helps with gradient flow
```

## 3.4 Loss Functions

```python
# MSE Loss (Mean Squared Error)
# Used for regression
# L = (1/n) × Σ(predicted - actual)²

mse = nn.MSELoss()
pred = torch.tensor([1.0, 2.0, 3.0])
target = torch.tensor([1.5, 2.0, 2.5])
loss = mse(pred, target)  # = ((0.5)² + (0)² + (0.5)²) / 3 = 0.167
```

## 3.5 Optimizers

```python
# Adam optimizer (most popular)
# Adaptive learning rate for each parameter
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# SGD (Stochastic Gradient Descent)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
```

## 3.6 Sinusoidal Positional Encoding

This is how we tell the network "what timestep are we at?"

```python
import torch
import numpy as np

class SinusoidalEmbedding(nn.Module):
    """
    Converts a scalar timestep into a vector using sin/cos functions.
    Same technique used in Transformers!
    
    Why? Neural networks need continuous inputs, not just integers.
    sin/cos gives unique patterns for each timestep.
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    
    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        
        # Create frequency bands
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        
        # Outer product: timestep × frequencies
        emb = t.unsqueeze(1) * emb.unsqueeze(0)
        
        # Concatenate sin and cos
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        return emb

# Example
embed = SinusoidalEmbedding(dim=32)
timesteps = torch.tensor([0, 100, 500, 999], dtype=torch.float)
embeddings = embed(timesteps)
print(embeddings.shape)  # torch.Size([4, 32])
```

**Why Sinusoidal?**
- Each timestep gets a unique pattern
- Nearby timesteps have similar embeddings
- The network can learn to "read" the timestep from this pattern

---

# 4. Diffusion Models Theory (DDPM)

## 4.1 The Big Picture

**Goal**: Learn to generate data (like 2D points that form a dinosaur shape)

**Core Idea**:
1. Take real data
2. Gradually destroy it by adding noise
3. Train a neural network to reverse the destruction
4. Generate new data by starting from noise and denoising

```
FORWARD PROCESS (destroying data):
Real Data → Add Noise → Add More Noise → ... → Pure Noise
   x₀    →    x₁     →      x₂       → ... →    x_T

REVERSE PROCESS (generating data):
Pure Noise → Remove Noise → Remove More → ... → Generated Data!
    x_T    →    x_{T-1}   →   x_{T-2}  → ... →     x₀
```

## 4.2 Forward Diffusion (Adding Noise)

### The Math

Given a clean data point x₀, we want to create a noisy version xₜ.

**Noise Schedule (β values):**

```
β (beta) controls how much noise to add at each step
Starts small, ends larger

β₁ = 0.0001  # At t=1, add tiny noise
β₂ = 0.0001  # At t=2, add tiny noise
...
β_T = 0.02   # At t=T (e.g., 1000), add more noise

Typically: linear schedule from 0.0001 to 0.02
```

**Derived Values:**

```
α_t = 1 - β_t              (how much signal to keep)
ᾱ_t = α₁ × α₂ × ... × α_t  (cumulative product)
```

**Key Formula (Jump to any timestep):**

```
x_t = √(ᾱ_t) × x₀ + √(1 - ᾱ_t) × ε

Where:
- x₀ = original clean data
- x_t = noisy data at timestep t
- ε ~ N(0, I) = random noise from standard normal distribution
- √(ᾱ_t) = how much of the original signal remains
- √(1 - ᾱ_t) = how much noise is added
```

### Intuition Table:

| Timestep | ᾱ_t | Signal | Noise | What it looks like |
|----------|-----|--------|-------|-------------------|
| t = 0 | 1.0 | 100% | 0% | Clean dino points |
| t = 100 | ~0.9 | 90% | 10% | Slightly fuzzy |
| t = 500 | ~0.5 | 50% | 50% | Half signal, half noise |
| t = 999 | ~0.01 | 1% | 99% | Almost pure noise |

### Code:

```python
class NoiseScheduler:
    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02):
        self.T = T
        
        # Linear noise schedule
        self.betas = torch.linspace(beta_start, beta_end, T)
        
        # α_t = 1 - β_t
        self.alphas = 1 - self.betas
        
        # ᾱ_t = cumulative product of alphas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
    
    def add_noise(self, x0, t, noise=None):
        """
        Add noise to clean data x0 at timestep t.
        
        Args:
            x0: Clean data, shape (batch, 2)
            t: Timesteps, shape (batch,)
            noise: Optional pre-generated noise
        
        Returns:
            xt: Noisy data
            noise: The noise that was added
        """
        if noise is None:
            noise = torch.randn_like(x0)
        
        # Get ᾱ_t for each sample in batch
        alpha_bar_t = self.alpha_bars[t].view(-1, 1)  # Shape: (batch, 1)
        
        # Apply formula: x_t = √(ᾱ_t) × x₀ + √(1 - ᾱ_t) × ε
        xt = torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1 - alpha_bar_t) * noise
        
        return xt, noise
```

## 4.3 Training Objective

**What does the network learn?**

The network learns to predict the noise that was added!

```
Given: noisy data x_t and timestep t
Predict: the noise ε that was added

Loss = MSE(predicted_noise, actual_noise)
     = ||ε_θ(x_t, t) - ε||²
```

**Why predict noise?** 
- If we know the noise, we can remove it!
- Subtracting predicted noise gives us cleaner data

### Training Algorithm:

```
For each training iteration:
    1. Sample clean point x₀ from dataset (e.g., dino points)
    2. Sample random timestep t ~ Uniform(1, T)
    3. Sample random noise ε ~ N(0, I)
    4. Create noisy version: x_t = √(ᾱ_t) × x₀ + √(1 - ᾱ_t) × ε
    5. Predict noise: ε_predicted = Network(x_t, t)
    6. Compute loss: L = MSE(ε_predicted, ε)
    7. Backpropagate and update weights
```

### Code:

```python
def train_step(model, scheduler, data, optimizer):
    # 1. Sample random points from dataset
    batch_size = 64
    idx = torch.randint(0, len(data), (batch_size,))
    x0 = data[idx]  # Shape: (64, 2)
    
    # 2. Sample random timesteps
    t = torch.randint(0, scheduler.T, (batch_size,))  # Shape: (64,)
    
    # 3 & 4. Add noise
    xt, noise = scheduler.add_noise(x0, t)
    
    # 5. Predict noise
    noise_pred = model(xt, t)
    
    # 6. Compute loss
    loss = nn.MSELoss()(noise_pred, noise)
    
    # 7. Backpropagate
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    return loss.item()
```

## 4.4 Reverse Process (Sampling/Generating)

To generate new data, we:
1. Start with pure random noise x_T ~ N(0, I)
2. Iteratively denoise: x_T → x_{T-1} → ... → x_0

### DDPM Sampling Formula:

```
For t = T, T-1, ..., 1:
    
    # Predict noise
    ε_pred = Network(x_t, t)
    
    # Compute mean
    μ = (1/√α_t) × (x_t - (β_t / √(1 - ᾱ_t)) × ε_pred)
    
    # Sample (add small noise for stochasticity, except at t=0)
    if t > 0:
        z ~ N(0, I)
        x_{t-1} = μ + √β_t × z
    else:
        x_{t-1} = μ
```

### Intuition:
1. Use network to predict "how much noise is in x_t?"
2. Compute what the "mean" (expected denoised value) should be
3. Add a little random noise to maintain diversity (except at last step)

### Code:

```python
@torch.no_grad()
def sample_ddpm(model, scheduler, n_samples=1000):
    model.eval()
    device = next(model.parameters()).device
    
    # Start from pure noise
    x = torch.randn(n_samples, 2, device=device)
    
    # Iterate backwards through timesteps
    for t in reversed(range(scheduler.T)):
        # Create batch of same timestep
        t_batch = torch.full((n_samples,), t, device=device, dtype=torch.long)
        
        # Predict noise
        noise_pred = model(x, t_batch)
        
        # Get scheduler values
        alpha = scheduler.alphas[t]
        alpha_bar = scheduler.alpha_bars[t]
        beta = scheduler.betas[t]
        
        # Compute mean: μ = (1/√α_t) × (x_t - (β_t / √(1 - ᾱ_t)) × ε_pred)
        mean = (1 / torch.sqrt(alpha)) * (
            x - (beta / torch.sqrt(1 - alpha_bar)) * noise_pred
        )
        
        # Add noise (except at final step)
        if t > 0:
            noise = torch.randn_like(x)
            x = mean + torch.sqrt(beta) * noise
        else:
            x = mean
    
    return x
```

## 4.5 The Neural Network Architecture

For 2D points, we use a simple MLP (Multi-Layer Perceptron):

```python
class NoisePredictor(nn.Module):
    """
    Predicts the noise in a noisy 2D point.
    
    Input: 
        - x: noisy 2D point (batch, 2)
        - t: timestep (batch,)
    
    Output:
        - predicted noise (batch, 2)
    """
    def __init__(self, hidden_dim=256, time_dim=64):
        super().__init__()
        
        # Timestep embedding
        self.time_embed = SinusoidalEmbedding(time_dim)
        
        # MLP layers
        self.network = nn.Sequential(
            nn.Linear(2 + time_dim, hidden_dim),  # Input: point + time embedding
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2)  # Output: predicted noise (2D)
        )
    
    def forward(self, x, t):
        # Embed timestep
        t_emb = self.time_embed(t.float())  # Shape: (batch, time_dim)
        
        # Concatenate point and time embedding
        x_input = torch.cat([x, t_emb], dim=1)  # Shape: (batch, 2 + time_dim)
        
        # Predict noise
        return self.network(x_input)
```

---

# 5. DDIM (Faster Sampling)

## 5.1 Problem with DDPM

DDPM requires ALL T steps (e.g., 1000 steps) to generate one sample. This is slow!

## 5.2 DDIM Solution

DDIM (Denoising Diffusion Implicit Models) can skip steps!

**Key difference:**
- DDPM: Stochastic (adds random noise during sampling)
- DDIM: Deterministic (no random noise during sampling)

**Benefits:**
- Use only 50 or 100 steps instead of 1000
- Same trained network, different sampling procedure
- 10-20x faster!

## 5.3 DDIM Formula

```
x_{t-1} = √(ᾱ_{t-1}) × x₀_pred + √(1 - ᾱ_{t-1}) × ε_pred

Where x₀_pred = (x_t - √(1 - ᾱ_t) × ε_pred) / √(ᾱ_t)
```

### Code:

```python
@torch.no_grad()
def sample_ddim(model, scheduler, n_samples=1000, steps=50):
    """
    DDIM sampling - faster than DDPM!
    
    Args:
        model: Trained noise predictor
        scheduler: Noise scheduler
        n_samples: Number of points to generate
        steps: Number of denoising steps (can be << T)
    """
    model.eval()
    device = next(model.parameters()).device
    
    # Create subset of timesteps (e.g., [999, 979, 959, ..., 0] for 50 steps)
    timesteps = torch.linspace(scheduler.T - 1, 0, steps, dtype=torch.long, device=device)
    
    # Start from pure noise
    x = torch.randn(n_samples, 2, device=device)
    
    for i, t in enumerate(timesteps):
        t_batch = torch.full((n_samples,), t, device=device, dtype=torch.long)
        
        # Predict noise
        noise_pred = model(x, t_batch)
        
        # Get alpha_bar values
        alpha_bar_t = scheduler.alpha_bars[t]
        
        # Get alpha_bar for previous timestep
        if i < len(timesteps) - 1:
            t_prev = timesteps[i + 1]
            alpha_bar_prev = scheduler.alpha_bars[t_prev]
        else:
            alpha_bar_prev = torch.tensor(1.0, device=device)
        
        # Predict x0
        x0_pred = (x - torch.sqrt(1 - alpha_bar_t) * noise_pred) / torch.sqrt(alpha_bar_t)
        
        # DDIM update (deterministic - no random noise!)
        x = (torch.sqrt(alpha_bar_prev) * x0_pred + 
             torch.sqrt(1 - alpha_bar_prev) * noise_pred)
    
    return x
```

---

# 6. Complete Implementation

See the file `DDPM_Dino_Colab.ipynb` or `DDPM_Dino_Colab.py` for the complete 
implementation that you can run in Google Colab.

The implementation includes:
1. Data loading and preprocessing
2. Noise scheduler
3. Sinusoidal time embedding
4. Noise predictor network
5. Training loop
6. DDPM sampling
7. DDIM sampling (bonus - faster!)
8. Visualization
9. SHAP explainability (bonus!)

---

# 7. SHAP Explainability

## 7.1 What is SHAP?

SHAP (SHapley Additive exPlanations) answers: "Which features influenced the model's prediction?"

For our noise predictor:
- **Input features**: noisy x, noisy y, timestep embedding
- **SHAP shows**: Which inputs matter most for predicting noise?

## 7.2 What to Expect

The SHAP analysis will show:
1. **x_noisy and y_noisy** are most important (the network looks at WHERE the point is)
2. **Timestep embedding** matters (the network adjusts based on noise level)
3. At high timesteps (lots of noise): network relies more on time embedding
4. At low timesteps (little noise): network relies more on position

## 7.3 Interview Talking Point

> "I added SHAP explainability to understand my diffusion model better. The analysis 
> shows that the noise predictor primarily focuses on the spatial coordinates (x, y) 
> but also uses the timestep embedding to calibrate its predictions based on the 
> current noise level. This makes sense because predicting noise requires understanding 
> both where you are and how noisy the input is."

---

# 8. Interview Preparation

## 8.1 Key Questions & Answers

### Q1: What is a diffusion model?
> "A diffusion model is a generative model that learns by destroying data through 
> gradual noise addition (forward process) and training a network to reverse this 
> destruction (reverse process). To generate new data, we start from pure noise 
> and iteratively denoise."

### Q2: What does the network actually learn?
> "The network learns to predict the noise that was added to a clean sample. 
> Given a noisy input xₜ and timestep t, it predicts ε. We train with MSE loss 
> between predicted and actual noise."

### Q3: What is the forward diffusion formula?
> "xₜ = √(ᾱₜ) × x₀ + √(1 - ᾱₜ) × ε, where ᾱₜ is the cumulative product of alphas, 
> controlling how much signal vs noise is in xₜ."

### Q4: Why predict noise instead of the clean image?
> "Predicting noise is more stable and leads to better results. Also, the loss 
> landscape is smoother when predicting noise, making optimization easier."

### Q5: What is the difference between DDPM and DDIM?
> "DDPM is stochastic (adds random noise during sampling) and requires all T steps. 
> DDIM is deterministic and can skip steps, making it 10-20x faster while using 
> the same trained model."

### Q6: Explain your code's training loop.
> "Each iteration: (1) sample random clean points, (2) sample random timesteps, 
> (3) add noise using the forward formula, (4) predict noise with the network, 
> (5) compute MSE loss, (6) backpropagate and update weights."

### Q7: What is the purpose of sinusoidal time embedding?
> "It converts the integer timestep into a continuous vector the network can process. 
> The sin/cos pattern gives each timestep a unique signature while keeping nearby 
> timesteps similar."

## 8.2 Python/PyTorch OOP Questions

### Q: What is `__init__`?
> "The constructor method that runs when you create an object. In PyTorch, we use 
> it to define layers."

### Q: Why call `super().__init__()`?
> "To properly initialize the parent class (nn.Module). Without it, PyTorch can't 
> track parameters."

### Q: What does `self` mean?
> "It refers to the current instance of the class. Each object has its own attributes 
> accessed via self."

### Q: Explain `.backward()` and `.step()`.
> "`.backward()` computes gradients via backpropagation. `.step()` updates weights 
> using those gradients."

### Q: Why `.zero_grad()`?
> "PyTorch accumulates gradients by default. We must clear old gradients before 
> computing new ones each iteration."

### Q: What's the difference between `nn.Sequential` and defining a custom module?
> "Sequential is a shortcut for stacking layers linearly. Custom modules give more 
> control for complex architectures (skip connections, multiple inputs, etc.)."

## 8.3 Common Mistakes to Avoid

1. **Forgetting `super().__init__()`** → Parameters won't be tracked
2. **Forgetting `optimizer.zero_grad()`** → Gradients accumulate incorrectly
3. **Wrong device** → Tensors on CPU can't interact with tensors on GPU
4. **Not calling `model.eval()`** during inference → Affects BatchNorm/Dropout
5. **Not using `@torch.no_grad()`** during sampling → Wastes memory on gradients

## 8.4 Live Coding Practice

Practice implementing these from scratch:

### Simple MLP:
```python
class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )
    
    def forward(self, x):
        return self.layers(x)
```

### Training loop skeleton:
```python
model = MLP(10, 32, 2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

for epoch in range(100):
    optimizer.zero_grad()
    outputs = model(inputs)
    loss = criterion(outputs, targets)
    loss.backward()
    optimizer.step()
```

### Forward diffusion:
```python
def add_noise(x0, t, alpha_bars):
    noise = torch.randn_like(x0)
    alpha_bar_t = alpha_bars[t].view(-1, 1)
    xt = torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1 - alpha_bar_t) * noise
    return xt, noise
```

---

# Quick Reference Card

## Key Formulas

| Name | Formula |
|------|---------|
| Forward diffusion | xₜ = √(ᾱₜ) × x₀ + √(1 - ᾱₜ) × ε |
| Training loss | L = ‖ε - ε_θ(xₜ, t)‖² |
| DDPM mean | μ = (1/√αₜ)(xₜ - βₜ/√(1-ᾱₜ) × ε_pred) |
| DDPM sample | x_{t-1} = μ + √βₜ × z |
| DDIM sample | x_{t-1} = √(ᾱ_{t-1}) × x₀_pred + √(1-ᾱ_{t-1}) × ε_pred |

## Variable Definitions

| Symbol | Meaning |
|--------|---------|
| x₀ | Clean data |
| xₜ | Noisy data at timestep t |
| ε | Random noise ~ N(0, I) |
| βₜ | Noise schedule value at t |
| αₜ | 1 - βₜ |
| ᾱₜ | Product: α₁ × α₂ × ... × αₜ |
| T | Total timesteps (e.g., 1000) |
| ε_θ | Neural network (noise predictor) |

---

# Your Dino Dataset

The file `Datashape.tsv` contains 13 different shapes, each with 142 (x, y) points:
- dino, away, h_lines, v_lines, x_shape, star, dots, circle, bullseye, slant_up, slant_down, high_lines, wide_lines

For this assignment, you'll use only the **"dino"** dataset (142 points that form a T-Rex dinosaur).

The famous insight: All 13 datasets have nearly identical statistical properties (mean, std, correlation) but look completely different when visualized!

---

**Good luck with your interview! 🚀**
