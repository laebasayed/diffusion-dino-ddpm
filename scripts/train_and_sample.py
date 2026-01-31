"""
Train the DDPM on the dino dataset, generate 1000 points with both samplers, and
write every figure and number quoted in the README.

    python3 scripts/train_and_sample.py

Outputs land in figures/, plus figures/metrics.txt.
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from ddpm.data import load_dino, denormalize
from ddpm.diffusion import (chamfer_distance, coverage, sample_ddim, sample_ddpm,
                            train, q_sample)
from ddpm.network import NoisePredictor
from ddpm.schedule import make_schedule

FIGURES = os.path.join(HERE, "figures")
STEPS = 40000
SEED = 0


def plot_forward(schedule, data, path):
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.9))
    for ax, t in zip(axes, [0, 250, 500, 750, 999]):
        t_batch = torch.full((len(data),), t, dtype=torch.long)
        xt, _ = q_sample(schedule, data, t_batch,
                         noise=torch.randn(len(data), 2,
                                           generator=torch.Generator().manual_seed(42)))
        ax.scatter(xt[:, 0], xt[:, 1], s=8, alpha=0.6)
        ax.set_title(f"t = {t}")
        ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect("equal")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Forward diffusion ({schedule.name} schedule)", fontsize=13)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_loss(history, path):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(history, lw=0.5, alpha=0.35, color="#a0aec0")
    window = max(1, len(history) // 200)
    smooth = np.convolve(history, np.ones(window) / window, mode="valid")
    ax.plot(smooth, lw=1.6, color="#2b6cb0")
    ax.set_xlabel("training step"); ax.set_ylabel("noise MSE")
    ax.set_title("Training loss (smoothed)")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_results(raw, ddpm_pts, ddim_pts, path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].scatter(raw[:, 0], raw[:, 1], s=42, c="#2b6cb0")
    axes[0].set_title(f"Real dino ({len(raw)} points)")

    for ax, pts, label in ((axes[1], ddpm_pts, "DDPM, 1000 steps"),
                           (axes[2], ddim_pts, "DDIM, 50 steps")):
        ax.scatter(raw[:, 0], raw[:, 1], s=30, c="#2b6cb0", label="real")
        ax.scatter(pts[:, 0], pts[:, 1], s=5, c="#c53030", alpha=0.35,
                   label=f"generated ({len(pts)})")
        ax.set_title(label)
        ax.legend(fontsize=9, markerscale=2)

    for ax in axes:
        ax.set_aspect("equal"); ax.grid(alpha=0.3)
        ax.set_xlabel("x"); ax.set_ylabel("y")
    fig.suptitle("1000 generated points overlaid on the real dino", fontsize=13)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_schedules(data, path):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for name, colour in (("linear", "#b7791f"), ("cosine", "#2f855a")):
        s = make_schedule(name)
        ax.plot(s.alpha_bars.numpy(), color=colour, lw=1.8, label=f"{name}")
    ax.set_xlabel("timestep"); ax.set_ylabel(r"$\bar\alpha_t$")
    ax.set_title("Cumulative signal retained by each schedule")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    os.makedirs(FIGURES, exist_ok=True)
    raw, normalized = load_dino()
    data = torch.tensor(normalized, dtype=torch.float32)

    schedule = make_schedule("cosine")
    plot_forward(schedule, data, os.path.join(FIGURES, "forward_process.png"))
    plot_schedules(data, os.path.join(FIGURES, "schedules.png"))

    print(f"training on {len(data)} dino points, {schedule.name} schedule")

    # Seed before constructing the model: train() seeds the RNG too, but the initial
    # weights are drawn before that call, so without this line every run starts from a
    # different network and the reported metrics shift between runs.
    torch.manual_seed(SEED)
    model = NoisePredictor(hidden=256, time_dim=64, depth=3, n_freq=8)
    n_params = model.n_parameters
    model, history = train(model, schedule, data, steps=STEPS, seed=SEED)
    plot_loss(history, os.path.join(FIGURES, "training_loss.png"))

    # save before sampling, so a sampling-stage error does not waste the training run
    torch.save(model.state_dict(), os.path.join(HERE, "model.pt"))

    ddpm_norm = sample_ddpm(model, schedule, n=1000,
                            generator=torch.Generator().manual_seed(SEED))
    ddim_norm = sample_ddim(model, schedule, n=1000, steps=50,
                            generator=torch.Generator().manual_seed(SEED))

    # ablation: the same DDIM run without the x0 clamp
    ddim_unclipped = sample_ddim(model, schedule, n=1000, steps=50, x0_clip=None,
                                 generator=torch.Generator().manual_seed(SEED))

    ddpm_pts = denormalize(ddpm_norm.numpy(), raw)
    ddim_pts = denormalize(ddim_norm.numpy(), raw)
    unclipped_pts = denormalize(ddim_unclipped.numpy(), raw)

    plot_results(raw, ddpm_pts, ddim_pts, os.path.join(FIGURES, "generated_vs_real.png"))

    lines = [
        "Diffusion model on the 2D dino dataset - run summary",
        "",
        f"torch {torch.__version__}   numpy {np.__version__}   python {sys.version.split()[0]}",
        "",
        f"dataset points              {len(raw)}",
        f"network parameters          {n_params:,}",
        f"input encoding              Fourier features, 8 octaves",
        f"training steps              {STEPS}",
        f"schedule                    {schedule.name}",
        "",
        "chamfer distance is reported in both unit systems: it is measured on the",
        "normalised points, and the raw figure is 48.3x larger because the data span",
        "is 96.5 units, so the two numbers describe the same error.",
        "",
        f"chamfer DDPM   normalised   {chamfer_distance(ddpm_norm, normalized):.4f}",
        f"chamfer DDIM   normalised   {chamfer_distance(ddim_norm, normalized):.4f}",
        f"chamfer DDPM   raw units    {chamfer_distance(ddpm_pts, raw):.4f}",
        f"chamfer DDIM   raw units    {chamfer_distance(ddim_pts, raw):.4f}",
        "coverage is measured on the normalised points within a radius of 0.1,",
        "which is about 4.8 units on the original 96.5-unit span.",
        "",
        f"coverage DDPM                          {coverage(normalized, ddpm_norm, 0.1) * 100:.1f}%",
        f"coverage DDIM                          {coverage(normalized, ddim_norm, 0.1) * 100:.1f}%",
        "",
        f"DDIM x range, clamped       [{ddim_pts[:, 0].min():.1f}, {ddim_pts[:, 0].max():.1f}]",
        f"DDIM x range, unclamped     [{unclipped_pts[:, 0].min():.1f}, {unclipped_pts[:, 0].max():.1f}]",
        f"real x range                [{raw[:, 0].min():.1f}, {raw[:, 0].max():.1f}]",
        "",
        f"final training loss         {np.mean(history[-1000:]):.4f}",
    ]
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(FIGURES, "metrics.txt"), "w") as handle:
        handle.write(text + "\n")

    print("\nfigures written to", FIGURES)


if __name__ == "__main__":
    main()
