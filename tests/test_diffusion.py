"""
Checks for the diffusion implementation.

    python3 tests/test_diffusion.py

These assert properties that must hold regardless of how the model is tuned, rather
than comparing against stored outputs.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ddpm.data import load_dino, denormalize
from ddpm.diffusion import chamfer_distance, q_sample, sample_ddim, sample_ddpm, train
from ddpm.network import FourierFeatures, NoisePredictor, SinusoidalEmbedding
from ddpm.schedule import CosineSchedule, LinearSchedule, make_schedule


PASSED = []
FAILED = []


def check(condition, message):
    if condition:
        PASSED.append(message)
        print("PASS", message)
    else:
        FAILED.append(message)
        print("FAIL", message)


def test_schedule_monotonic():
    for cls in (LinearSchedule, CosineSchedule):
        s = cls(timesteps=1000)
        check(bool((s.betas > 0).all()), f"{cls.__name__}: all betas positive")
        check(bool((s.betas < 1).all()), f"{cls.__name__}: all betas below 1")
        check(bool((s.alpha_bars[1:] <= s.alpha_bars[:-1]).all()),
              f"{cls.__name__}: alpha_bar decreases monotonically")
        check(float(s.alpha_bars[0]) > 0.9,
              f"{cls.__name__}: starts near a clean signal ({float(s.alpha_bars[0]):.4f})")
        check(float(s.alpha_bars[-1]) < 0.01,
              f"{cls.__name__}: ends near pure noise ({float(s.alpha_bars[-1]):.2e})")


def test_forward_process_endpoints():
    s = make_schedule("cosine")
    x0 = torch.zeros(64, 2)

    xt, noise = q_sample(s, x0, torch.zeros(64, dtype=torch.long))
    check(torch.allclose(xt, noise * (1 - s.alpha_bars[0]).sqrt(), atol=1e-5),
          "at t=0 the sample is still almost the clean point")

    xt_end, _ = q_sample(s, x0, torch.full((64,), 999, dtype=torch.long))
    check(float(xt_end.std()) > 0.9,
          "at t=T-1 the sample is close to unit noise")


def test_embedding_properties():
    emb = SinusoidalEmbedding(64)
    t = torch.arange(0, 1000, dtype=torch.long)

    out = emb(t)
    check(out.shape == (1000, 64), f"embedding shape is (1000, 64), got {tuple(out.shape)}")
    check(torch.isfinite(out).all(), "embedding is finite for every timestep")
    check(float(out.abs().max()) <= 1.0 + 1e-6, "embedding values stay within [-1, 1]")

    # distinct timesteps should get distinct embeddings
    d = torch.cdist(emb(torch.tensor([0, 1, 500, 999])),
                    emb(torch.tensor([0, 1, 500, 999])))
    off_diagonal = d[~torch.eye(4, dtype=torch.bool)]
    check(float(off_diagonal.min()) > 1e-3, "different timesteps embed differently")


def test_fourier_features():
    ff = FourierFeatures(n_freq=8)
    x = torch.tensor([[0.3, -0.7], [1.0, 0.0]])
    out = ff(x)
    check(out.shape == (2, 2 + 4 * 8),
          f"Fourier features expand 2 inputs to {2 + 4 * 8}, got {tuple(out.shape)}")
    check(torch.isfinite(out).all(), "Fourier features are finite")
    check(float(out.abs().max()) <= 1.0 + 1e-6, "Fourier features stay within [-1, 1]")

    # the raw coordinates must pass through, so the network can still see position
    check(torch.allclose(out[:, :2], x), "the first two columns are the raw coordinates")

    # layout is [x, y, sin(2^k pi x)..., cos(2^k pi x)..., sin(2^k pi y)..., ...]
    # so within the sin-x block the last entry is the highest octave
    a = ff(torch.tensor([[0.0, 0.0]]))[0]
    b = ff(torch.tensor([[1e-3, 0.0]]))[0]
    diff = (a - b).abs()
    low_octave_x = float(diff[2])
    high_octave_x = float(diff[2 + 7])
    check(high_octave_x > low_octave_x,
          f"higher octaves vary faster ({low_octave_x:.5f} -> {high_octave_x:.5f})")
    check(float(diff[18:26].sum()) > 0,
          "a change in x also moves the sin-y block, because the frequencies are shared")

    ff0 = FourierFeatures(n_freq=0)
    check(torch.allclose(ff0(x), x), "n_freq=0 makes the module an identity")


def test_ddim_stable_at_many_steps():
    """
    Regression test for the NaN failure: with float32 arithmetic and no guard band,
    DDIM produced NaNs once the step count reached about 200, because the update
    divides by sqrt(alpha_bar) which is around 5e-5 at t=999.
    """
    model = NoisePredictor(hidden=32, time_dim=16)
    s = make_schedule("cosine")

    for steps in (50, 100, 200, 500):
        pts = sample_ddim(model, s, n=64, steps=steps,
                          generator=torch.Generator().manual_seed(0))
        check(bool(torch.isfinite(pts).all()),
              f"DDIM output is finite at {steps} steps")

    clamps = sample_ddim(model, s, n=32, steps=100, x0_clip=None,
                         generator=torch.Generator().manual_seed(0))
    check(bool(torch.isfinite(clamps).all()),
          "DDIM is finite with the clamp disabled (ablation path)")


def test_ddim_guard_band():
    """The guard band must bound the output, however badly the network behaves."""
    class Garbage(torch.nn.Module):
        def forward(self, x, t):
            return torch.full_like(x, 1e6)

    pts = sample_ddim(Garbage(), make_schedule("cosine"), n=32, steps=20,
                      guard=3.0, generator=torch.Generator().manual_seed(0))
    check(bool(torch.isfinite(pts).all()), "DDIM survives a divergent network")
    check(float(pts.abs().max()) <= 3.0 + 1e-5,
          f"output stays inside the guard band ({float(pts.abs().max()):.3f})")


def test_normalisation_roundtrip():
    raw, norm = load_dino()
    check(raw.shape == (142, 2), f"dino has 142 points, got {raw.shape}")
    check(abs(norm.min() + 1.0) < 1e-5 and abs(norm.max() - 1.0) < 1e-5,
          "normalised points span exactly [-1, 1]")

    back = denormalize(norm, raw)
    check(float(abs(back - raw).max()) < 1e-4, "denormalise inverts normalise")

    # a shared scale factor preserves the aspect ratio: the ratio of the spans must
    # be unchanged. The spans themselves differ, because the shape is not square.
    norm_ratio = float((norm.max(axis=0) - norm.min(axis=0))[0]
                       / (norm.max(axis=0) - norm.min(axis=0))[1])
    raw_ratio = float((raw.max(axis=0) - raw.min(axis=0))[0]
                      / (raw.max(axis=0) - raw.min(axis=0))[1])
    check(abs(norm_ratio - raw_ratio) < 1e-5,
          f"aspect ratio preserved ({raw_ratio:.4f} -> {norm_ratio:.4f})")
    check(raw_ratio > 0.1 and raw_ratio < 10.0, "the raw shape is not degenerate")


def test_chamfer_properties():
    a = torch.rand(200, 2, generator=torch.Generator().manual_seed(0))
    check(chamfer_distance(a, a) < 1e-6, "chamfer of a set with itself is zero")

    # for a dense random set, shifting by d gives a chamfer well below d
    b = a + 0.5
    check(chamfer_distance(a, b) > 0.2, "chamfer grows when a set is shifted")
    check(chamfer_distance(a, a + 5.0) > chamfer_distance(a, b),
          "a larger shift gives a larger chamfer")
    check(abs(chamfer_distance(a, b) - chamfer_distance(b, a)) < 1e-6,
          "chamfer is symmetric")


def test_ddim_deterministic():
    """DDIM has no noise injection, so a fixed seed must give identical samples."""
    model = NoisePredictor(hidden=32, time_dim=16)
    s = make_schedule("cosine")

    x1 = sample_ddim(model, s, n=32, steps=20,
                     generator=torch.Generator().manual_seed(3))
    x2 = sample_ddim(model, s, n=32, steps=20,
                     generator=torch.Generator().manual_seed(3))
    check(torch.allclose(x1, x2), "DDIM is deterministic for a fixed seed")

    x3 = sample_ddim(model, s, n=32, steps=20,
                     generator=torch.Generator().manual_seed(4))
    check(not torch.allclose(x1, x3), "a different seed gives a different result")


def test_training_reduces_loss():
    """A short run on a simple target should still learn something."""
    torch.manual_seed(0)
    data = torch.randn(500, 2) * 0.3
    model = NoisePredictor(hidden=64, time_dim=32)
    s = make_schedule("cosine")

    model, history = train(model, s, data, steps=600, batch_size=128, seed=0,
                           log_every=0)

    early = sum(history[:100]) / 100
    late = sum(history[-100:]) / 100
    check(late < early, f"loss falls over training ({early:.3f} -> {late:.3f})")
    check(late < 1.0, f"final loss is below pure-noise level ({late:.3f})")


def test_ddpm_sampler_shape_and_range():
    model = NoisePredictor(hidden=32, time_dim=16)
    s = make_schedule("cosine")
    pts = sample_ddpm(model, s, n=50, generator=torch.Generator().manual_seed(0))
    check(pts.shape == (50, 2), f"DDPM returns (n, 2), got {tuple(pts.shape)}")
    check(torch.isfinite(pts).all(), "DDPM output is finite")


def main():
    test_schedule_monotonic()
    test_forward_process_endpoints()
    test_embedding_properties()
    test_fourier_features()
    test_ddim_stable_at_many_steps()
    test_ddim_guard_band()
    test_normalisation_roundtrip()
    test_chamfer_properties()
    test_ddim_deterministic()
    test_training_reduces_loss()
    test_ddpm_sampler_shape_and_range()

    print()
    print(f"{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
