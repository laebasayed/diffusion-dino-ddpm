"""
The noise-prediction network.

The DDPM objective is to predict the noise that was added, not the clean point. The
network therefore takes a noisy 2D point and a timestep, and returns a 2D noise
estimate of the same shape.

The timestep is embedded sinusoidally, the same construction used for position
encoding in Transformers: each timestep maps to a distinct pattern of sines and
cosines at geometrically spaced frequencies, so nearby timesteps get similar
embeddings and the network can interpolate between them.
"""

import math

import torch
import torch.nn as nn


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("embedding dimension must be even")
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, dtype=torch.float32) / (half - 1)
        )
        angles = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([angles.sin(), angles.cos()], dim=1)


class NoisePredictor(nn.Module):
    """MLP over [noisy point, timestep embedding] -> predicted noise."""

    def __init__(self, hidden=128, time_dim=64, depth=3):
        super().__init__()
        self.embedding = SinusoidalEmbedding(time_dim)

        layers = [nn.Linear(2 + time_dim, hidden), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers += [nn.Linear(hidden, 2)]
        self.network = nn.Sequential(*layers)

    def forward(self, x, t):
        return self.network(torch.cat([x, self.embedding(t)], dim=1))
