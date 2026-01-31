# diffusion-dino-ddpm

A denoising diffusion probabilistic model (DDPM) written from scratch and trained on
the 2D **"dino"** dataset — 142 points that trace the outline of a dinosaur — with a
DDIM sampler, three ablations, and 45 property tests.

The brief required the diffusion logic to be implemented by hand, with PyTorch allowed
only for tensors, autograd, optimisers and layers. No diffusion library is used: the
forward process, the noise-prediction loss, the reverse process and the DDIM update are
all in [`ddpm/diffusion.py`](ddpm/diffusion.py).

![Generated points overlaid on the real dino](figures/generated_vs_real.png)

## The required result

1000 points generated from the trained model, overlaid on the 142 real points. Both
samplers reproduce the outline: the generated cloud sits on the shape, with coverage of
every real point.

| | DDPM (1000 steps) | DDIM (50 steps) |
| --- | --- | --- |
| **Chamfer distance** (normalised) | **0.0177** | **0.0207** |
| **Coverage** of real points, r = 0.05 | 100% | 98.6% |
| **Coverage**, r = 0.10 | 100% | 100% |
| Network calls | 1000 | 50 |
| Sampling | stochastic | deterministic |
| Output x range | 21.0 – 99.0 | 22.0 – 98.4 |
| Real x range | 22.3 – 98.2 | 22.3 – 98.2 |

Chamfer distance is the mean nearest-neighbour distance in each direction: lower is
better, and 0 means the two point sets coincide. It is measured on the normalised
`[-1, 1]` points. The data spans 96.5 units, so the same error in original units is
0.86 for DDPM and 1.00 for DDIM — the numbers differ by a factor of 48.3, and they
describe the same error.

DDIM reaches comparable quality with **20× fewer network calls**, because it takes a
deterministic trajectory and can skip timesteps.

## What drives the quality

Three choices were measured rather than assumed. Each was changed on its own, with
everything else fixed, at 40,000 training steps.

| Configuration | Chamfer |
| --- | --- |
| Linear schedule, plain MLP | 0.0415 |
| Cosine schedule, plain MLP | 0.0386 |
| Cosine schedule + Fourier coordinate features | **0.0207** |

**Cosine noise schedule.** The linear DDPM schedule destroys the signal abruptly late
in the process, leaving little to learn from on a small 2D dataset. The cosine schedule
(Nichol & Dhariwal, 2021) decays it more evenly.

![Schedules](figures/schedules.png)

**Fourier features on the coordinates.** A plain MLP sees a linear function of `(x, y)`,
so detail much finer than a hidden unit's width is hard to represent. Lifting the
coordinates onto sines and cosines at eight geometrically spaced frequencies gives the
network the high-frequency basis it needs. This is the single largest improvement:
**0.0386 → 0.0207**, and visually the difference between a thick band and a readable
outline.

**Clamping `x0` in DDIM.** The sampler recovers the clean point by dividing by
`sqrt(alpha_bar)`, which is about 5e-5 at `t = 999`, so any noise error is amplified
by four orders of magnitude. Clamping `x0` to the data range is worth about 3.9×:

| Seed | Chamfer, no clamp | Chamfer, clamped to 1.1 |
| --- | --- | --- |
| 0 | 0.0793 | 0.0207 |
| 1 | 0.0782 | 0.0201 |
| 2 | 0.0786 | 0.0198 |
| **mean** | **0.0787** | **0.0202** |

The unclamped samples stay roughly in range rather than blowing up, but the shape is
visibly looser. The float64 arithmetic and guard band that keep the sampler finite at
large step counts are described under Numerical stability below.

## How it works

**Forward process.** Noise is added over T = 1000 steps. Because the transitions are
Gaussian, any timestep can be sampled directly from the clean point without walking the
chain:

```
x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps
```

![Forward process](figures/forward_process.png)

**The network.** A 157,442-parameter MLP takes a noisy point and a timestep and predicts
the noise that was added. The timestep is embedded sinusoidally, the same construction
as positional encoding in Transformers, so the network can interpolate between
timesteps. The point is lifted with Fourier features before entering the MLP.

**Training.** Sample a clean point, a timestep and noise; form `x_t`; minimise the MSE
between predicted and true noise. The loss is the simple DDPM objective — no
variational bound is computed. An exponential moving average of the weights is kept and
used for sampling.

![Training loss](figures/training_loss.png)

**Sampling.** DDPM starts from noise and denoises over all 1000 steps, injecting fresh
noise at each. DDIM follows a deterministic trajectory and may skip steps, so it
produces comparable samples in 50 calls.

## Numerical stability

Two failure modes were found by testing, and both are covered by regression tests.

**DDIM produced NaN at 200 or more steps.** The sampler recovers the clean point as
`x0 = (x_t - sqrt(1 - a_bar) * eps) / sqrt(a_bar)`, and `sqrt(a_bar)` is about 5e-5 at
`t = 999`. A moderate noise error is therefore amplified by four orders of magnitude,
and in float32 the amplified values overflow the network's activations. At 200 steps,
1000 sampled points contained 22 NaNs, and the Chamfer distance came back as `inf`.
Doing the update in float64 and clamping the value handed back to the model keeps every
step finite at 50, 100, 200 and 500 steps. There is a test that runs all four.

**The unclamped ablation needs a guard too.** With `x0_clip=None` the arithmetic still
has to stay finite, so the guard band is applied independently of the clamp. A test
feeds the sampler a network that returns `1e6` and checks the output stays bounded.

**The run is seeded before the model is built.** `train()` seeds the RNG, but the initial
weights are drawn before that call, so without an explicit seed every run started from a
different network and the reported metrics shifted between runs. With the seed moved
earlier, two consecutive runs produce identical figures and identical metrics.

## Reproducibility

Every figure and every number in this README is written by one command, and the run is
deterministic:

```bash
python3 -m pip install -r requirements.txt
python3 scripts/train_and_sample.py      # about 90 s on CPU (measured)
python3 tests/test_diffusion.py          # 45 checks
```

Sampling is stable across random seeds. Three seeds gave Chamfer 0.0198, 0.0201 and
0.0207 (mean 0.0202), so the reported value is not the result of a lucky draw.

## Layout

```
ddpm/
  schedule.py    linear and cosine noise schedules
  network.py     Fourier features, sinusoidal timestep embedding, MLP
  diffusion.py   forward process, training, DDPM and DDIM samplers, metrics
  data.py        loading and normalising the dino points
scripts/
  train_and_sample.py   trains, samples, writes every figure and metrics.txt
tests/
  test_diffusion.py     45 property and regression checks
docs/
  DDPM_Complete_Learning_Guide.md   background notes on OOP, PyTorch and the theory
```

## The dataset

`data/Datashape.tsv` holds 13 shapes of 142 points each (dino, star, circle, x_shape,
bullseye and several line patterns). Only `dino` is used. Points are scaled to
`[-1, 1]` with **one shared scale factor for both axes**, so the aspect ratio is
preserved — normalising x and y independently would distort the dinosaur. A test checks
that the ratio before and after normalisation is identical.

## Known limitations

- **The outline has thickness.** Generated points follow the shape, but as a thin band
  rather than a one-point-wide curve: Chamfer 0.0177 means an average offset of under 2%
  of the data span. With 142 training points that is close to the information limit; a
  probability-flow ODE sampler would sharpen it further at the cost of more network
  calls.
- **One shape.** Only `dino` is modelled. The other twelve datasets are in the TSV but
  unused.
- **2D points only.** The network is an MLP over two coordinates. It would not transfer
  to images without being replaced by a U-Net, and it has no notion of conditioning or
  class labels.
- **The DDIM clamp is a workaround, not a cure.** It bounds the error rather than
  eliminating it; the underlying cause is that the noise estimate is imperfect where
  `alpha_bar` is tiny. Training with a loss weighted towards low-noise timesteps is the
  principled fix.

## References

- Ho, Jain & Abbeel, *Denoising Diffusion Probabilistic Models* (2020) — the forward
  process, the training objective and the DDPM sampler.
- Song, Meng & Ermon, *Denoising Diffusion Implicit Models* (2021) — the deterministic
  sampler and the `x0` reconstruction used here.
- Nichol & Dhariwal, *Improved Denoising Diffusion Probabilistic Models* (2021) — the
  cosine schedule.
- Tancik et al., *Fourier Features Let Networks Learn High Frequency Functions in Low
  Dimensional Domains* (2020) — the coordinate encoding.

## License

MIT — see [LICENSE](LICENSE).
