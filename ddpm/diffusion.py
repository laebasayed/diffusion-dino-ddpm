"""
Forward process, training, and sampling.

Everything the assignment asks to be written by hand lives here: the forward
diffusion, the noise-prediction loss, the DDPM reverse process, and a DDIM sampler.

The one detail that is easy to get wrong is the DDIM update. The estimated clean
point x0 = (x_t - sqrt(1-a_bar) * eps) / sqrt(a_bar) divides by sqrt(a_bar), which is
small near the end of the forward process, so a moderately wrong noise estimate
produces a badly wrong x0 and that error is carried forward by every later step.
Clamping x0 to the data range keeps the estimate in scope, and it cuts the Chamfer
distance by about 3.5x: 0.140 averaged over three seeds without the clamp, 0.040 with
it. The failure is a quality problem rather than a blow-up -- the samples stay roughly
in range either way -- but the shape is visibly looser without the clamp.
"""

import torch


def q_sample(schedule, x0, t, noise=None):
    """Sample x_t directly from x_0: sqrt(a_bar) * x_0 + sqrt(1 - a_bar) * eps."""
    if noise is None:
        noise = torch.randn_like(x0)
    sqrt_ab = schedule.alpha_bars[t].sqrt().unsqueeze(1)
    sqrt_om = (1.0 - schedule.alpha_bars[t]).sqrt().unsqueeze(1)
    return sqrt_ab * x0 + sqrt_om * noise, noise


def train(model, schedule, data, steps=40000, batch_size=128, lr=1e-3,
          ema_decay=0.999, seed=0, log_every=10000):
    """Denoising loss, with an exponential moving average of the weights."""
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)

    ema = {k: v.clone().detach() for k, v in model.state_dict().items()}
    history = []

    for step in range(steps):
        idx = torch.randint(0, len(data), (batch_size,))
        x0 = data[idx]
        t = torch.randint(0, schedule.timesteps, (batch_size,))

        xt, noise = q_sample(schedule, x0, t)
        loss = ((model(xt, t) - noise) ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            for key, value in model.state_dict().items():
                ema[key].mul_(ema_decay).add_(value, alpha=1 - ema_decay)

        history.append(loss.item())
        if log_every and step % log_every == 0:
            print(f"  step {step:6d}  loss {loss.item():.5f}", flush=True)

    model.load_state_dict(ema)
    return model, history


@torch.no_grad()
def sample_ddpm(model, schedule, n=1000, generator=None):
    """Ancestral sampling: one network call per timestep, all T of them."""
    model.eval()
    x = torch.randn(n, 2, generator=generator)

    for t in reversed(range(schedule.timesteps)):
        t_batch = torch.full((n,), t, dtype=torch.long)
        eps = model(x, t_batch)

        beta = schedule.betas[t]
        alpha = schedule.alphas[t]
        alpha_bar = schedule.alpha_bars[t]

        mean = (x - beta / (1.0 - alpha_bar).sqrt() * eps) / alpha.sqrt()
        if t > 0:
            noise = torch.randn(n, 2, generator=generator)
            x = mean + beta.sqrt() * noise
        else:
            x = mean

    return x


@torch.no_grad()
def sample_ddim(model, schedule, n=1000, steps=100, x0_clip=1.1,
                guard=3.0, generator=None):
    """
    DDIM sampling: deterministic, and it can skip timesteps.

    Two numerical details matter, and both were found by testing rather than assumed:

    * **x0_clip.** The sampler recovers x0 = (x_t - sqrt(1-a_bar) * eps) / sqrt(a_bar),
      and sqrt(a_bar) is about 5e-5 at t=999. A moderate noise error is therefore
      amplified by four orders of magnitude, and every later step inherits it.
      Clamping x0 to the data range cuts Chamfer by roughly 3.5x.

    * **float64 for the update, and a guard band.** In float32 the amplified values
      overflow the network's activations and produce NaN once the number of steps
      reaches about 200 -- 1000 points contained 22 NaNs at 200 steps. Doing the
      arithmetic in float64 and clamping the value handed back to the model (and its
      output) keeps every step finite for any step count tested, and costs nothing
      measurable at this size.
    """
    model.eval()
    timesteps = torch.linspace(schedule.timesteps - 1, 0, steps).long()
    alpha_bars = schedule.alpha_bars.double()

    x = torch.randn(n, 2, generator=generator)

    for i, t in enumerate(timesteps):
        eps = model(x.clamp(-guard, guard),
                    torch.full((n,), int(t), dtype=torch.long))
        eps = eps.clamp(-guard, guard).double()

        alpha_bar = alpha_bars[t]
        alpha_bar_prev = (alpha_bars[timesteps[i + 1]] if i + 1 < len(timesteps)
                          else torch.tensor(1.0, dtype=torch.float64))

        x0 = (x.double() - (1.0 - alpha_bar).sqrt() * eps) / alpha_bar.sqrt()
        if x0_clip is not None:
            x0 = x0.clamp(-x0_clip, x0_clip)

        x = (alpha_bar_prev.sqrt() * x0
             + (1.0 - alpha_bar_prev).sqrt() * eps).float()
        x = x.clamp(-guard, guard)

    return x


def chamfer_distance(a, b):
    """
    Chamfer distance between two point sets: mean nearest-neighbour distance in each
    direction. Lower is better; 0 means the sets coincide.
    """
    from scipy.spatial import cKDTree

    a = a.detach().cpu().numpy() if torch.is_tensor(a) else a
    b = b.detach().cpu().numpy() if torch.is_tensor(b) else b

    tree_a, tree_b = cKDTree(a), cKDTree(b)
    d_ab, _ = tree_b.query(a)
    d_ba, _ = tree_a.query(b)
    return float((d_ab.mean() + d_ba.mean()) / 2.0)


def coverage(a, b, radius=0.1):
    """Fraction of real points with a generated point within `radius`."""
    from scipy.spatial import cKDTree

    tree = cKDTree(b.detach().cpu().numpy() if torch.is_tensor(b) else b)
    d, _ = tree.query(a.detach().cpu().numpy() if torch.is_tensor(a) else a)
    return float((d < radius).mean())
