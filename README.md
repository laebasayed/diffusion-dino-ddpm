# diffusion-dino-ddpm

A denoising diffusion probabilistic model (DDPM) trained from scratch on the 2D
**"dino"** dataset — 142 points that trace the outline of a dinosaur — plus a DDIM
sampler and the ablations that show why the design choices matter.

The assignment asked for the diffusion logic to be written by hand, with PyTorch
allowed only for tensors, autograd, optimisers and layers. No diffusion library is
used: the forward process, the noise-prediction loss, the reverse process and the DDIM
update are all in [`ddpm/diffusion.py`](ddpm/diffusion.py).

![Generated points overlaid on the real dino](figures/generated_vs_real.png)

## Results

1000 points generated from the trained model, compared against the 142 real points.

| | DDPM (1000 steps) | DDIM (50 steps) |
| --- | --- | --- |
| **Chamfer distance** (normalised) | 0.0402 | 0.0403 |
| **Coverage** of real points, r = 0.1 | 100% | 100% |
| Network calls | 1000 | 50 |
| Sampling is | stochastic | deterministic |

Chamfer distance is the mean nearest-neighbour distance in each direction: lower is
better, and 0 means the sets coincide. It is reported on the normalised `[-1, 1]`
points; the data spans 96.5 units, so the same error expressed in the original units is about
1.94.

DDIM reaches the same quality with **20× fewer network calls**, because it can skip
timesteps and needs no noise injection.

## The dataset

`data/Datashape.tsv` holds 13 shapes of 142 points each (dino, star, circle, x_shape,
bullseye, and several line patterns). Only `dino` is used. Points are scaled to
`[-1, 1]` using **one shared scale factor for both axes**, so the shape keeps its
aspect ratio — normalising x and y independently would distort the dinosaur.

## How it works

**Forward process.** Noise is added over T = 1000 steps. Because the transitions are
Gaussian, any timestep can be sampled directly from the clean point without stepping
through the chain:

```
x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps
```

![Forward process](figures/forward_process.png)

**The network.** A small MLP (41,858 parameters) that takes a noisy point and a
timestep, and predicts the noise that was added. The timestep is embedded with
sinusoids at geometrically spaced frequencies, the same construction as positional
encoding in Transformers, so the network can interpolate between timesteps it has seen.

**Training.** Sample a clean point, a timestep and noise; form `x_t`; minimise the MSE
between the predicted and true noise. The loss is the simple DDPM objective — no
variational bound is computed. An exponential moving average of the weights is kept and
used for sampling, which noticeably steadies the output.

![Training loss](figures/training_loss.png)

**Sampling.** DDPM starts from noise and denoises over all 1000 steps, injecting fresh
noise at each one. DDIM uses the same trained network but follows a deterministic
trajectory and may skip steps, so it produces comparable samples in 50 calls.

## Two choices that mattered

**Cosine noise schedule instead of linear.** The cosine schedule (Nichol & Dhariwal,
2021) decays the signal more evenly across the process. On a small 2D dataset the
linear schedule destroys the shape very abruptly late on, leaving the model little to
learn from; switching schedules lowered Chamfer over the same network and step budget.

![Schedules](figures/schedules.png)

**Clamping the estimated clean point in DDIM.** DDIM recovers the clean point as
`x0 = (x_t - sqrt(1 - a_bar) * eps) / sqrt(a_bar)`, and `sqrt(a_bar)` is small near the
end of the forward process, so a moderately wrong noise estimate yields a badly wrong
`x0` that every later step inherits. Clamping `x0` to the data range roughly halves the
error:

| Seed | Chamfer, no clamp | Chamfer, clamped to 1.1 |
| --- | --- | --- |
| 0 | 0.1421 | 0.0403 |
| 1 | 0.1355 | 0.0407 |
| 2 | 0.1416 | 0.0376 |
| **mean** | **0.1397** | **0.0395** |

That is a **3.5× reduction**, and it holds across every seed tested. The unclamped
samples do not blow up to absurd coordinates — they stay roughly in range — but the
shape is visibly looser, because each step inherits the previous step's error.

## Layout

```
ddpm/
  schedule.py    linear and cosine noise schedules
  network.py     sinusoidal timestep embedding and the noise-prediction MLP
  diffusion.py   forward process, training loop, DDPM and DDIM samplers, metrics
  data.py        loading and normalising the dino points
scripts/
  train_and_sample.py   trains, samples, writes every figure and metrics.txt
docs/
  DDPM_Complete_Learning_Guide.md   background notes on OOP, PyTorch and the theory
```

## Run it

```bash
python3 -m pip install -r requirements.txt
python3 scripts/train_and_sample.py
```

Training 40,000 steps takes about 35 seconds on CPU. Every figure in this README and
`figures/metrics.txt` are written by that one command. The run is fully seeded — the
model is constructed after `torch.manual_seed` — so two consecutive runs produce
identical figures and identical metrics.

## Known limitations

- **The output is a cloud, not a pencil line.** With 142 training points the model
  learns the region the outline occupies rather than the outline itself, so generated
  points cluster along the shape but with visible thickness. More data, or a
  probability-flow formulation, would sharpen it.
- **One shape.** Only `dino` is modelled. The other twelve datasets are present in the
  TSV but unused.
- **No conditional or higher-dimensional extension.** The network is a plain MLP over
  2D points; it has no notion of class labels, and would not transfer to images without
  being replaced by a U-Net.
- **The Chamfer numbers are sensitive to the seed.** Three seeds gave 0.0376 to 0.0407
  for DDIM, so treat the third decimal place as noise.
- **Small dataset.** 142 points is enough to learn a region but not a fine contour;
  see the first limitation above.

## License

MIT — see [LICENSE](LICENSE).
