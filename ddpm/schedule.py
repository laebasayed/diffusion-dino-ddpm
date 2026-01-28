"""
Noise schedules for the diffusion process.

Two schedules are provided. The linear one is the original DDPM schedule and is what
the first version of this project used; the cosine one comes from Nichol & Dhariwal,
"Improved Denoising Diffusion Probabilistic Models" (2021) and behaves much better on
a small 2D dataset, because it destroys the signal more gradually at the end of the
forward process.

For 142 points in the plane the linear schedule destroys the signal very abruptly
late in the process; the cosine schedule decays more evenly and gave a lower Chamfer
distance over the same network and step budget.
"""

import torch


class LinearSchedule:
    """The DDPM 2020 schedule: beta rises linearly from beta_start to beta_end."""

    name = "linear"

    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=0.02):
        self.timesteps = timesteps
        self.betas = torch.linspace(beta_start, beta_end, timesteps)
        self._derive()

    def _derive(self):
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)


class CosineSchedule:
    """
    Cosine schedule. alpha_bar decreases as a cosine, so the middle of the process
    gets more steps and the endpoints are smoother.
    """

    name = "cosine"

    def __init__(self, timesteps=1000, s=0.008):
        self.timesteps = timesteps
        steps = torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
        f = torch.cos((steps + s) / (1.0 + s) * torch.pi / 2.0) ** 2
        alpha_bars = f / f[0]

        betas = 1.0 - alpha_bars[1:] / alpha_bars[:-1]
        self.betas = betas.clamp(1e-8, 0.999).to(torch.float32)
        self._derive()

    def _derive(self):
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)


SCHEDULES = {"linear": LinearSchedule, "cosine": CosineSchedule}


def make_schedule(name="cosine", timesteps=1000):
    if name not in SCHEDULES:
        raise ValueError(f"unknown schedule {name!r}, choose from {sorted(SCHEDULES)}")
    return SCHEDULES[name](timesteps=timesteps)
