"""Sampling utilities.

Design goals:
  - No global config or global device.
  - All sampling functions are pure given inputs (lb/ub, radius_fn, etc.).
  - One place (`sample_collocation`) selects a strategy based on a string.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Literal
import argparse

import torch
import matplotlib.pyplot as plt
import numpy as np

from core.helpers import make_stenosis_geom, load_config, get_device


SamplingType = Literal["uniform", "lhs"]


def lhs_unit(n: int, d: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """
    Latin Hypercube Sampling in the unit hypercube [0,1]^d.
    returned shapes
    x.shape == [n, d]
    """

    u = torch.rand(n, d, device=device, dtype=dtype)
    x = torch.empty(n, d, device=device, dtype=dtype)
    for j in range(d):
        perm = torch.randperm(n, device=device)
        x[:, j] = (perm + u[:, j]) / n

    return x


def sample_uniform(
    n: int,
    radius_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    lb: torch.Tensor,
    ub: torch.Tensor,
    device: torch.device,
    transient: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Uniformly sample interior points in a stenosis vessel.

    x and t are of uniform distribution in [lb, ub].
    y is of uniform distribution in [-R(x), +R(x)] so points are always inside the vessel.

    returned shapes:
    x.shape = [n, 1]
    y.shape = [n, 1]
    t.shape = [n, 1]

    """

    x = lb[0] + (ub[0] - lb[0]) * torch.rand(n, 1, device=device, dtype=lb.dtype)
    r = radius_fn(x)
    y = (2.0 * torch.rand(n, 1, device=device, dtype=lb.dtype) - 1.0) * r

    if transient:
        t = lb[2] + (ub[2] - lb[2]) * torch.rand(n, 1, device=device, dtype=lb.dtype)
        return x, y, t
    else:
        return x, y

def sample_lhs(
    n: int,
    radius_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    lb: torch.Tensor,
    ub: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    LHS sample interior points in the vessel.
    
    returned shapes:
    x.shape = [n, 1]
    y.shape = [n, 1]
    t.shape = [n, 1]
    """

    u = lhs_unit(n, 3, device=device, dtype=lb.dtype)  # (ux, uy, ut)
    x = lb[0] + (ub[0] - lb[0]) * u[:, 0:1]
    t = lb[2] + (ub[2] - lb[2]) * u[:, 2:3]
    r = radius_fn(x)
    y = (2.0 * u[:, 1:2] - 1.0) * r
    return x, y, t

def sample_adaptive_steady(
    n: int,
    points: torch.Tensor,                               # shape [n, 2]
    scores: torch.Tensor,                               # shape [n, 1]
    radius_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    lb: torch.Tensor,                                   # shape [3, ]
    ub: torch.Tensor,                                   # shape [3, ]
    device: torch.device,
    rand_frac: float = 0.30,
    power: float = 1.0,
    jitter_x_frac: float = 0.02,
    jitter_t_frac: float = 0.02,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    
    s = torch.clamp(scores, min=0.0)
    if torch.all(s <= 0):
        raise ValueError("all scores are <= 0; cannot build an adaptive sampling distribution")

    k_adapt = int((1.0 - rand_frac) * n)
    k_rand = n - k_adapt

    eps = 1e-12
    probs = (s + eps).pow(power)
    probs = probs / probs.sum()

    idx = torch.multinomial(probs, num_samples=max(k_adapt, 1), replacement=True)

    x0 = points[idx, 0:1]

    x_scale = float(ub[0] - lb[0])

    x = x0 + (jitter_x_frac * x_scale) * torch.randn_like(x0)
    x = torch.clamp(x, float(lb[0]), float(ub[0]))

    r = radius_fn(x)
    y = (2.0 * torch.rand_like(x) - 1.0) * r

    if k_rand > 0:
        xu, yu = sample_uniform(k_rand, radius_fn, lb=lb, ub=ub, device=device, transient=False)
        x = torch.cat([x, xu], dim=0)
        y = torch.cat([y, yu], dim=0)

    return x, y


def sample_adaptive(
    n: int,
    points: torch.Tensor,                               # shape [n, 3]
    scores: torch.Tensor,                               # shape [n, 1]
    radius_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    lb: torch.Tensor,                                   # shape [3, ]
    ub: torch.Tensor,                                   # shape [3, ]
    device: torch.device,
    rand_frac: float = 0.30,
    power: float = 1.0,
    jitter_x_frac: float = 0.02,
    jitter_t_frac: float = 0.02,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Residual-guided resampling.

    Strategy:
      1) Sample indices with probability ∝ (score + eps)^power
      2) Jitter x and t locally
      3) Re-sample y uniformly in [-R(x), +R(x)]
      4) Mix in `rand_frac` uniformly sampled points for exploration

    returned shapes:
    x.shape = [n, 1]
    y.shape = [n, 1]
    t.shape = [n, 1]     
    """

    if points.ndim == 2 and points.shape[1] == 1 and (points.shape[0] % 3 == 0):
        points = points.reshape(-1, 3)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N,3); got {tuple(points.shape)}")

    scores = scores.reshape(-1)
    if scores.numel() != points.shape[0]:
        raise ValueError("scores and points must have matching leading dimension")

    points = points.to(device=device, dtype=lb.dtype)
    scores = scores.to(device=device, dtype=lb.dtype)

    s = torch.clamp(scores, min=0.0)
    if torch.all(s <= 0):
        raise ValueError("all scores are <= 0; cannot build an adaptive sampling distribution")

    k_adapt = int((1.0 - rand_frac) * n)
    k_rand = n - k_adapt

    eps = 1e-12
    probs = (s + eps).pow(power)
    probs = probs / probs.sum()

    idx = torch.multinomial(probs, num_samples=max(k_adapt, 1), replacement=True)

    x0 = points[idx, 0:1]
    t0 = points[idx, 2:3]

    x_scale = float(ub[0] - lb[0])
    t_scale = float(ub[2] - lb[2])

    x = x0 + (jitter_x_frac * x_scale) * torch.randn_like(x0)
    t = t0 + (jitter_t_frac * t_scale) * torch.randn_like(t0)
    x = torch.clamp(x, float(lb[0]), float(ub[0]))
    t = torch.clamp(t, float(lb[2]), float(ub[2]))

    r = radius_fn(x)
    y = (2.0 * torch.rand_like(x) - 1.0) * r

    if k_rand > 0:
        xu, yu, tu = sample_uniform(k_rand, radius_fn, lb=lb, ub=ub, device=device)
        x = torch.cat([x, xu], dim=0)
        y = torch.cat([y, yu], dim=0)
        t = torch.cat([t, tu], dim=0)

    return x, y, t


def sample_collocation(
    n: int,
    radius_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    lb: torch.Tensor,
    ub: torch.Tensor,
    device: torch.device,
    sampling_type: str = "lhs",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    stype = sampling_type.lower().strip()
    if stype == "uniform":
        return sample_uniform(n, radius_fn, lb=lb, ub=ub, device=device)
    if stype == "lhs":
        return sample_lhs(n, radius_fn, lb=lb, ub=ub, device=device)
    raise ValueError(f"Unknown sampling type: {sampling_type!r}")

def fixed_sample(config: dict[str, Any], exp: str = "experiment_1") -> tuple[list[float], list[float], list[float]]:
    """
    Build deterministic evaluation points and save them as CSV.

    Points are generated on an evenly spaced grid over:
      - x in [lb_x, ub_x] of length nx*ny*nt
      - eta in [-1, 1] (mapped to y via y = eta * R(x)) of length nx*ny*nt
      - t in [lb_t, ub_t] of length nx*ny*nt
    """

    device = get_device()

    dtype = getattr(torch, str(config.get("ftype")).split(".")[-1])

    phys = config["experiments"][exp]
    samp = config["sampling"]

    lb = torch.tensor(phys["lb"], dtype=dtype, device=device)
    ub = torch.tensor(phys["ub"], dtype=dtype, device=device)

    nx = int(samp.get("eval_nx"))
    ny = int(samp.get("eval_ny"))
    nt = int(samp.get("eval_nt"))

    geom = make_stenosis_geom(
        lb,
        ub,
        severity=float(phys["stenosis_severity"]),
        x_center=float(phys["stenosis_center"]),
        width=float(phys["width"]),
    )
    radius_fn = geom["radius"]

    x_vec = torch.linspace(lb[0], ub[0], nx, device=device, dtype=dtype)
    eta_vec = torch.linspace(-1.0, 1.0, ny, device=device, dtype=dtype)
    t_vec = torch.linspace(lb[2], ub[2], nt, device=device, dtype=dtype)

    x_grid, eta_grid, t_grid = torch.meshgrid(x_vec, eta_vec, t_vec, indexing="ij")

    if config["sampling"]["eval_points_mode"] == "uniform":
         r_grid = ub[1].detach().clone().to(device=device, dtype=dtype) 
    elif config["sampling"]["eval_points_mode"] == "stenosed":
        r_grid = radius_fn(x_grid.reshape(-1, 1)).reshape_as(x_grid)
    y_grid = eta_grid * r_grid

    x = x_grid.reshape(-1).detach().cpu().tolist()
    y = y_grid.reshape(-1).detach().cpu().tolist()
    t = t_grid.reshape(-1).detach().cpu().tolist()

    return x, y, t

def write_sample(
                x: list[float],
                y: list[float], 
                t: list[float],
                exp: str,
                out_dir: str = r".//data//eval data",
                filename: str = "evalpoints",
                ) -> None:
    
    out_root = Path(out_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)
    fname = f"{filename}_{exp}.csv"
    out_path = out_root / fname

    with out_path.open("w", encoding="utf-8") as f:
        f.write("x,y,t\n")
        for xi, yi, ti in zip(x, y, t):
            f.write(f"{xi},{yi},{ti}\n")

def read_sample(
                exp: str,
                in_dir: str = r".//data//eval data",
                filename: str = "evalpoints",
                ) -> tuple[list[float], list[float], list[float]]:

    in_root = Path(in_dir).expanduser()
    fname = f"{filename}_{exp}.csv"
    in_path = in_root / fname

    x, y, t = [], [], []
    with in_path.open("r", encoding="utf-8") as f:
        next(f)  # skip header
        for line in f:
            xi, yi, ti = line.strip().split(",")
            x.append(float(xi))
            y.append(float(yi))
            t.append(float(ti))

    return x, y, t

def plot_sample(x: list[float], y: list[float], t: list[float], exp: str, spacial_unit: str, in_dir: str = r".//data//eval data") -> None:

    x = np.array(x)
    y = np.array(y)
    t = np.array(t)

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(x, y, c=t, cmap="viridis", s=5, alpha=0.7)
    plt.colorbar(scatter, label="t")
    plt.title(f"Fixed Sample Points for {exp}")
    plt.xlabel(f"x, [{spacial_unit}]")
    plt.ylabel(f"y, [{spacial_unit}]")
    plt.axis("equal")
    plt.grid(True)
    
    plt.savefig(f"{in_dir}//fixed_sample_{exp}.png", dpi=300)

if __name__ == "__main__":

    config = load_config()

    for exp in config["experiments"].keys():

        spacial_unit = config.get('experiments').get(exp).get("spacial_unit")

        x, y, t = fixed_sample(config, exp)
        write_sample(x, y, t, exp)
        plot_sample(x, y, t, spacial_unit=spacial_unit, exp=exp)