from __future__ import annotations

import argparse
import json
import math
import random
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
import yaml

from models import ParamStenosisPINN


DEFAULT_CONFIG: Dict[str, Any] = {
    "data": {
        "velocity_csv": "velu_s_x_u_y.csv",
        "pressure_csv": "pressure_s_y_x_p.csv",
        "output_dir": "predictions",
        "train_severities": [0.1, 0.3, 0.5, 0.6],
        "predict_severity": 0.4,
    },
    "geometry": {
        "length": 0.035,
        "r0": 0.0035,
        "x_center": 0.0175,
        "half_width": 0.007,
    },
    "model": {"hidden": 96, "depth": 5, "activation": "tanh"},
    "physics": {
        "use_physics_loss": True,
        "use_boundary_loss": True,
        "rho": 998.2,
        "nu": 1.0018e-6,
        "inlet_u_max": None,
        "outlet_pressure": 0.0,
        "n_interior": 2048,
        "n_inlet": 256,
        "n_outlet": 256,
        "n_wall": 512,
        "resample_points_each_epoch": True,
    },
    "training": {
        "seed": 1234,
        "lr": 1.0e-3,
        "adam_epochs": 8000,
        "lbfgs_steps": 300,
        "print_every": 500,
        "weight_supervised_u": 1.0,
        "weight_supervised_v": 1.0,
        "weight_supervised_p": 1.0,
        "weight_physics": 1.0,
        "weight_continuity": 1.0,
        "weight_momentum_x": 1.0,
        "weight_momentum_y": 1.0,
        "weight_inlet": 1.0,
        "weight_outlet": 1.0,
        "weight_wall": 1.0,
    },
    "prediction": {"pred_nx": 220, "pred_ny": 80, "make_plots": True},
}


def recursive_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge a YAML config into defaults."""
    out = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = recursive_update(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}
    cfg = recursive_update(DEFAULT_CONFIG, user_cfg)
    cfg["_config_path"] = str(path.resolve())
    return cfg


def save_yaml(payload: Dict[str, Any], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_existing_path(path_str: str) -> Path:
    """Resolve a data path, also trying this script's directory."""
    path = Path(path_str)
    if path.exists():
        return path
    script_dir_path = Path(__file__).resolve().parent / path_str
    if script_dir_path.exists():
        return script_dir_path
    raise FileNotFoundError(
        f"Could not find required file: {path_str}. Put it beside training.py or set the path in configs.yaml."
    )


def read_csv_clean(path: Path, required: Iterable[str], optional: Iterable[str] = ()) -> pd.DataFrame:
    """Read CSV, strip column whitespace, validate required columns, keep required+optional columns."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing required columns {missing}. Found: {list(df.columns)}")
    keep = list(required) + [c for c in optional if c in df.columns and c not in required]
    return df[keep].copy()


def mask_by_severities(values: pd.Series, severities: Iterable[float], tol: float = 1.0e-10) -> np.ndarray:
    mask = np.zeros(len(values), dtype=bool)
    arr = values.to_numpy(dtype=float)
    for s in severities:
        mask |= np.isclose(arr, float(s), atol=tol, rtol=0.0)
    return mask


def standardize_np(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x - mean) / std


def unstandardize_np(xn: np.ndarray, mean: float, std: float) -> np.ndarray:
    return xn * std + mean


def to_tensor(array: np.ndarray, device: torch.device, requires_grad: bool = False) -> torch.Tensor:
    tensor = torch.as_tensor(array, dtype=torch.float32, device=device)
    if requires_grad:
        tensor = tensor.clone().detach().requires_grad_(True)
    return tensor


def stenosis_profile_np(x: np.ndarray, x_center: float, half_width: float) -> np.ndarray:
    z = (x - x_center) / half_width
    inside = np.abs(z) <= 1.0
    value = 0.5 * (1.0 + np.cos(math.pi * z))
    return np.where(inside, value, np.zeros_like(z))


def vessel_radius_np(x: np.ndarray, severity: float | np.ndarray, cfg: Dict[str, Any]) -> np.ndarray:
    geo = cfg["geometry"]
    return geo["r0"] * (1.0 - severity * stenosis_profile_np(x, geo["x_center"], geo["half_width"]))


def stenosis_profile_torch(x: torch.Tensor, x_center: float, half_width: float) -> torch.Tensor:
    z = (x - x_center) / half_width
    inside = z.abs() <= 1.0
    value = 0.5 * (1.0 + torch.cos(math.pi * z))
    return torch.where(inside, value, torch.zeros_like(z))


def vessel_radius_torch(x: torch.Tensor, severity: torch.Tensor, cfg: Dict[str, Any]) -> torch.Tensor:
    geo = cfg["geometry"]
    return geo["r0"] * (1.0 - severity * stenosis_profile_torch(x, geo["x_center"], geo["half_width"]))


def build_prediction_grid(cfg: Dict[str, Any], severity: float | None = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Structured grid inside the stenosed vessel."""
    geo = cfg["geometry"]
    pred_cfg = cfg["prediction"]
    severity = float(cfg["data"]["predict_severity"] if severity is None else severity)
    nx, ny = int(pred_cfg["pred_nx"]), int(pred_cfg["pred_ny"])
    x_line = np.linspace(0.0, geo["length"], nx)
    eta = np.linspace(-1.0, 1.0, ny)
    X = np.zeros((ny, nx), dtype=np.float64)
    Y = np.zeros((ny, nx), dtype=np.float64)
    S = np.full((ny, nx), severity, dtype=np.float64)
    for j, xj in enumerate(x_line):
        rj = float(vessel_radius_np(np.asarray(xj), severity, cfg))
        X[:, j] = xj
        Y[:, j] = eta * rj
    return X, Y, S


def prepare_data(cfg: Dict[str, Any], device: torch.device):
    """Load CSV data, split by severity, build tensors and scalers."""
    vel_path = resolve_existing_path(cfg["data"]["velocity_csv"])
    pressure_path = resolve_existing_path(cfg["data"]["pressure_csv"])

    vel = read_csv_clean(vel_path, required=("s", "x", "y", "u"), optional=("v",))
    pressure = read_csv_clean(pressure_path, required=("s", "x", "y", "p"))

    train_severities = tuple(float(s) for s in cfg["data"]["train_severities"])
    pred_s = float(cfg["data"]["predict_severity"])

    train_v = vel[mask_by_severities(vel["s"], train_severities)].reset_index(drop=True)
    train_p = pressure[mask_by_severities(pressure["s"], train_severities)].reset_index(drop=True)
    test_v = vel[mask_by_severities(vel["s"], (pred_s,))].reset_index(drop=True)
    test_p = pressure[mask_by_severities(pressure["s"], (pred_s,))].reset_index(drop=True)

    if train_v.empty:
        raise ValueError("No velocity rows found for data.train_severities.")
    if train_p.empty:
        raise ValueError("No pressure rows found for data.train_severities.")

    geo = cfg["geometry"]
    xys_mean = np.asarray([geo["length"] / 2.0, 0.0, np.mean(train_severities)], dtype=np.float64)
    xys_std = np.asarray([geo["length"] / 2.0, geo["r0"], np.std(train_severities)], dtype=np.float64)
    xys_std[xys_std == 0.0] = 1.0

    u_mean = float(train_v["u"].mean())
    u_std = float(train_v["u"].std(ddof=0)) or 1.0
    if "v" in train_v.columns:
        v_mean = float(train_v["v"].mean())
        v_std = float(train_v["v"].std(ddof=0)) or u_std or 1.0
        has_v_data = True
    else:
        v_mean = 0.0
        v_std = u_std or 1.0
        has_v_data = False

    p_mean = float(train_p["p"].mean())
    p_std = float(train_p["p"].std(ddof=0)) or 1.0

    v_xys = train_v[["x", "y", "s"]].to_numpy(dtype=np.float64)
    p_xys = train_p[["x", "y", "s"]].to_numpy(dtype=np.float64)

    tensors = {
        "v_xys_norm": to_tensor(standardize_np(v_xys, xys_mean, xys_std), device),
        "v_xys_phys": to_tensor(v_xys, device),
        "u_norm": to_tensor(((train_v["u"].to_numpy(dtype=np.float64) - u_mean) / u_std)[:, None], device),
        "p_xys_norm": to_tensor(standardize_np(p_xys, xys_mean, xys_std), device),
        "p_xys_phys": to_tensor(p_xys, device),
        "p_norm": to_tensor(((train_p["p"].to_numpy(dtype=np.float64) - p_mean) / p_std)[:, None], device),
    }
    if has_v_data:
        tensors["v_norm"] = to_tensor(((train_v["v"].to_numpy(dtype=np.float64) - v_mean) / v_std)[:, None], device)

    # Infer inlet umax if not explicitly provided.
    inlet_u_max = cfg["physics"].get("inlet_u_max")
    if inlet_u_max is None:
        min_x = float(train_v["x"].min())
        dx_tol = max(geo["length"] * 1.0e-6, 1.0e-12)
        inlet_rows = train_v[np.isclose(train_v["x"].to_numpy(dtype=float), min_x, atol=dx_tol, rtol=0.0)]
        if inlet_rows.empty:
            inlet_rows = train_v.nsmallest(max(1, min(100, len(train_v))), "x")
        inlet_u_max = float(inlet_rows["u"].max())

    scalers = {
        "xys_mean": xys_mean.tolist(),
        "xys_std": xys_std.tolist(),
        "u_mean": u_mean,
        "u_std": u_std,
        "v_mean": v_mean,
        "v_std": v_std,
        "p_mean": p_mean,
        "p_std": p_std,
        "has_v_data": has_v_data,
        "inlet_u_max": float(inlet_u_max),
    }

    frames = {
        "velocity_all": vel,
        "pressure_all": pressure,
        "train_velocity": train_v,
        "train_pressure": train_p,
        "test_velocity": test_v,
        "test_pressure": test_p,
    }
    return tensors, scalers, frames


def scaler_tensor(scalers: Dict[str, Any], key: str, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(scalers[key], dtype=torch.float32, device=device)


def normalize_xys(xys_phys: torch.Tensor, scalers: Dict[str, Any], device: torch.device) -> torch.Tensor:
    mean = scaler_tensor(scalers, "xys_mean", device)
    std = scaler_tensor(scalers, "xys_std", device)
    return (xys_phys - mean) / std


def predict_norm_from_phys(
    model: ParamStenosisPINN,
    xys_phys: torch.Tensor,
    scalers: Dict[str, Any],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return model.pred_norm(normalize_xys(xys_phys, scalers, device))


def predict_phys_from_phys(
    model: ParamStenosisPINN,
    xys_phys: torch.Tensor,
    scalers: Dict[str, Any],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    u_n, v_n, p_n = predict_norm_from_phys(model, xys_phys, scalers, device)
    u = u_n * float(scalers["u_std"]) + float(scalers["u_mean"])
    v = v_n * float(scalers["v_std"]) + float(scalers["v_mean"])
    p = p_n * float(scalers["p_std"]) + float(scalers["p_mean"])
    return u, v, p


def sample_uniform_severity(n: int, cfg: Dict[str, Any], device: torch.device) -> torch.Tensor:
    severities = torch.as_tensor(cfg["data"]["train_severities"], dtype=torch.float32, device=device)
    s_min = torch.min(severities)
    s_max = torch.max(severities)
    return s_min + (s_max - s_min) * torch.rand(n, 1, device=device)


def sample_interior_points(n: int, cfg: Dict[str, Any], device: torch.device) -> torch.Tensor:
    geo = cfg["geometry"]
    x = geo["length"] * torch.rand(n, 1, device=device)
    s = sample_uniform_severity(n, cfg, device)
    radius = vessel_radius_torch(x, s, cfg)
    eta = 2.0 * torch.rand(n, 1, device=device) - 1.0
    # Keep slightly away from the wall for stable second derivatives.
    y = 0.98 * eta * radius
    return torch.cat([x, y, s], dim=1).requires_grad_(True)


def sample_inlet_points(n: int, cfg: Dict[str, Any], device: torch.device) -> torch.Tensor:
    geo = cfg["geometry"]
    x = torch.zeros(n, 1, device=device)
    s = sample_uniform_severity(n, cfg, device)
    y = (2.0 * torch.rand(n, 1, device=device) - 1.0) * geo["r0"]
    return torch.cat([x, y, s], dim=1)


def sample_outlet_points(n: int, cfg: Dict[str, Any], device: torch.device) -> torch.Tensor:
    geo = cfg["geometry"]
    x = torch.full((n, 1), float(geo["length"]), device=device)
    s = sample_uniform_severity(n, cfg, device)
    y = (2.0 * torch.rand(n, 1, device=device) - 1.0) * geo["r0"]
    return torch.cat([x, y, s], dim=1)


def sample_wall_points(n: int, cfg: Dict[str, Any], device: torch.device) -> torch.Tensor:
    geo = cfg["geometry"]
    x = geo["length"] * torch.rand(n, 1, device=device)
    s = sample_uniform_severity(n, cfg, device)
    radius = vessel_radius_torch(x, s, cfg)
    sign = torch.where(torch.rand(n, 1, device=device) < 0.5, -torch.ones_like(radius), torch.ones_like(radius))
    y = sign * radius
    return torch.cat([x, y, s], dim=1)


def grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]


def navier_stokes_loss(
    model: ParamStenosisPINN,
    xys_int: torch.Tensor,
    scalers: Dict[str, Any],
    cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Steady incompressible 2D Navier-Stokes residual loss in physical units."""
    if xys_int.numel() == 0:
        zero = torch.zeros((), dtype=torch.float32, device=device)
        return {"loss_continuity": zero, "loss_momentum_x": zero, "loss_momentum_y": zero}

    u, v, p = predict_phys_from_phys(model, xys_int, scalers, device)

    du = grad(u, xys_int)
    dv = grad(v, xys_int)
    dp = grad(p, xys_int)

    u_x, u_y = du[:, 0:1], du[:, 1:2]
    v_x, v_y = dv[:, 0:1], dv[:, 1:2]
    p_x, p_y = dp[:, 0:1], dp[:, 1:2]

    u_xx = grad(u_x, xys_int)[:, 0:1]
    u_yy = grad(u_y, xys_int)[:, 1:2]
    v_xx = grad(v_x, xys_int)[:, 0:1]
    v_yy = grad(v_y, xys_int)[:, 1:2]

    rho = float(cfg["physics"]["rho"])
    nu = float(cfg["physics"]["nu"])

    continuity = u_x + v_y
    momentum_x = u * u_x + v * u_y + (1.0 / rho) * p_x - nu * (u_xx + u_yy)
    momentum_y = u * v_x + v * v_y + (1.0 / rho) * p_y - nu * (v_xx + v_yy)

    return {
        "loss_continuity": torch.mean(continuity**2),
        "loss_momentum_x": torch.mean(momentum_x**2),
        "loss_momentum_y": torch.mean(momentum_y**2),
    }


def boundary_loss(
    model: ParamStenosisPINN,
    scalers: Dict[str, Any],
    cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Inlet, outlet, and wall losses from the supplied algorithm image."""
    phys = cfg["physics"]
    geo = cfg["geometry"]
    zero = torch.zeros((), dtype=torch.float32, device=device)
    losses: Dict[str, torch.Tensor] = {"loss_inlet": zero, "loss_outlet": zero, "loss_wall": zero}

    if not bool(phys.get("use_boundary_loss", True)):
        return losses

    if int(phys["n_inlet"]) > 0:
        inlet = sample_inlet_points(int(phys["n_inlet"]), cfg, device)
        u_n, v_n, _ = predict_norm_from_phys(model, inlet, scalers, device)
        y = inlet[:, 1:2]
        u_max = float(scalers.get("inlet_u_max", 1.0))
        u_target = u_max * (1.0 - (y / float(geo["r0"])) ** 2)
        v_target = torch.zeros_like(u_target)
        u_target_n = (u_target - float(scalers["u_mean"])) / float(scalers["u_std"])
        v_target_n = (v_target - float(scalers["v_mean"])) / float(scalers["v_std"])
        losses["loss_inlet"] = torch.mean((u_n - u_target_n) ** 2) + torch.mean((v_n - v_target_n) ** 2)

    if int(phys["n_outlet"]) > 0:
        outlet = sample_outlet_points(int(phys["n_outlet"]), cfg, device)
        _, _, p_n = predict_norm_from_phys(model, outlet, scalers, device)
        p_target = torch.full_like(p_n, float(phys["outlet_pressure"]))
        p_target_n = (p_target - float(scalers["p_mean"])) / float(scalers["p_std"])
        losses["loss_outlet"] = torch.mean((p_n - p_target_n) ** 2)

    if int(phys["n_wall"]) > 0:
        wall = sample_wall_points(int(phys["n_wall"]), cfg, device)
        u_n, v_n, _ = predict_norm_from_phys(model, wall, scalers, device)
        u_zero_n = (0.0 - float(scalers["u_mean"])) / float(scalers["u_std"])
        v_zero_n = (0.0 - float(scalers["v_mean"])) / float(scalers["v_std"])
        losses["loss_wall"] = torch.mean((u_n - u_zero_n) ** 2) + torch.mean((v_n - v_zero_n) ** 2)

    return losses


def compute_loss(
    model: ParamStenosisPINN,
    tensors: Dict[str, torch.Tensor],
    scalers: Dict[str, Any],
    cfg: Dict[str, Any],
    device: torch.device,
    fixed_interior: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    train_cfg = cfg["training"]
    phys_cfg = cfg["physics"]

    u_pred_n, v_pred_n, _ = model.pred_norm(tensors["v_xys_norm"])
    _, _, p_pred_n = model.pred_norm(tensors["p_xys_norm"])

    loss_supervised_u = torch.mean((u_pred_n - tensors["u_norm"]) ** 2)
    if "v_norm" in tensors:
        loss_supervised_v = torch.mean((v_pred_n - tensors["v_norm"]) ** 2)
    else:
        loss_supervised_v = torch.zeros((), dtype=torch.float32, device=device)
    loss_supervised_p = torch.mean((p_pred_n - tensors["p_norm"]) ** 2)

    loss_terms: Dict[str, torch.Tensor] = {
        "loss_supervised_u": loss_supervised_u,
        "loss_supervised_v": loss_supervised_v,
        "loss_supervised_p": loss_supervised_p,
        "loss_continuity": torch.zeros((), dtype=torch.float32, device=device),
        "loss_momentum_x": torch.zeros((), dtype=torch.float32, device=device),
        "loss_momentum_y": torch.zeros((), dtype=torch.float32, device=device),
        "loss_inlet": torch.zeros((), dtype=torch.float32, device=device),
        "loss_outlet": torch.zeros((), dtype=torch.float32, device=device),
        "loss_wall": torch.zeros((), dtype=torch.float32, device=device),
    }

    if bool(phys_cfg.get("use_physics_loss", True)) and int(phys_cfg["n_interior"]) > 0:
        if fixed_interior is None or bool(phys_cfg.get("resample_points_each_epoch", True)):
            xys_int = sample_interior_points(int(phys_cfg["n_interior"]), cfg, device)
        else:
            xys_int = fixed_interior.clone().detach().requires_grad_(True)
        loss_terms.update(navier_stokes_loss(model, xys_int, scalers, cfg, device))

    loss_terms.update(boundary_loss(model, scalers, cfg, device))

    total = (
        float(train_cfg["weight_supervised_u"]) * loss_terms["loss_supervised_u"]
        + float(train_cfg["weight_supervised_v"]) * loss_terms["loss_supervised_v"]
        + float(train_cfg["weight_supervised_p"]) * loss_terms["loss_supervised_p"]
        + float(train_cfg["weight_physics"])
        * (
            float(train_cfg["weight_continuity"]) * loss_terms["loss_continuity"]
            + float(train_cfg["weight_momentum_x"]) * loss_terms["loss_momentum_x"]
            + float(train_cfg["weight_momentum_y"]) * loss_terms["loss_momentum_y"]
        )
        + float(train_cfg["weight_inlet"]) * loss_terms["loss_inlet"]
        + float(train_cfg["weight_outlet"]) * loss_terms["loss_outlet"]
        + float(train_cfg["weight_wall"]) * loss_terms["loss_wall"]
    )

    metrics = {"loss": float(total.detach().cpu())}
    metrics.update({k: float(v.detach().cpu()) for k, v in loss_terms.items()})
    return total, metrics


def train_model(
    model: ParamStenosisPINN,
    tensors: Dict[str, torch.Tensor],
    scalers: Dict[str, Any],
    cfg: Dict[str, Any],
    device: torch.device,
) -> pd.DataFrame:
    history: list[Dict[str, Any]] = []
    train_cfg = cfg["training"]
    adam = optim.Adam(model.parameters(), lr=float(train_cfg["lr"]))

    fixed_interior = None
    if not bool(cfg["physics"].get("resample_points_each_epoch", True)) and int(cfg["physics"]["n_interior"]) > 0:
        fixed_interior = sample_interior_points(int(cfg["physics"]["n_interior"]), cfg, device).detach()

    for epoch in range(1, int(train_cfg["adam_epochs"]) + 1):
        adam.zero_grad(set_to_none=True)
        loss, metrics = compute_loss(model, tensors, scalers, cfg, device, fixed_interior=fixed_interior)
        loss.backward()
        adam.step()

        if epoch == 1 or epoch % int(train_cfg["print_every"]) == 0 or epoch == int(train_cfg["adam_epochs"]):
            row = {"stage": "adam", "epoch": epoch, **metrics}
            history.append(row)
            print(
                f"Adam {epoch:6d}/{int(train_cfg['adam_epochs'])}: "
                f"loss={metrics['loss']:.4e}, "
                f"u={metrics['loss_supervised_u']:.4e}, p={metrics['loss_supervised_p']:.4e}, "
                f"cont={metrics['loss_continuity']:.4e}, "
                f"mx={metrics['loss_momentum_x']:.4e}, my={metrics['loss_momentum_y']:.4e}, "
                f"bc={(metrics['loss_inlet'] + metrics['loss_outlet'] + metrics['loss_wall']):.4e}"
            )

    if int(train_cfg["lbfgs_steps"]) > 0:
        print(f"Starting LBFGS refinement for up to {int(train_cfg['lbfgs_steps'])} iterations")
        lbfgs = optim.LBFGS(
            model.parameters(),
            max_iter=int(train_cfg["lbfgs_steps"]),
            tolerance_grad=1.0e-10,
            tolerance_change=1.0e-12,
            history_size=100,
            line_search_fn="strong_wolfe",
        )
        closure_calls = {"n": 0}

        def closure() -> torch.Tensor:
            lbfgs.zero_grad(set_to_none=True)
            loss, _ = compute_loss(model, tensors, scalers, cfg, device, fixed_interior=fixed_interior)
            loss.backward()
            closure_calls["n"] += 1
            return loss

        lbfgs.step(closure)
        loss, metrics = compute_loss(model, tensors, scalers, cfg, device, fixed_interior=fixed_interior)
        row = {"stage": "lbfgs", "epoch": closure_calls["n"], **metrics}
        history.append(row)
        print(f"LBFGS done after {closure_calls['n']} closure calls: loss={metrics['loss']:.4e}")

    return pd.DataFrame(history)


@torch.no_grad()
def predict_dataframe(
    model: ParamStenosisPINN,
    cfg: Dict[str, Any],
    scalers: Dict[str, Any],
    device: torch.device,
    severity: float | None = None,
) -> pd.DataFrame:
    X, Y, S = build_prediction_grid(cfg, severity=severity)
    xys = np.column_stack([X.reshape(-1), Y.reshape(-1), S.reshape(-1)])
    xys_t = to_tensor(xys, device)
    u, v, p = predict_phys_from_phys(model, xys_t, scalers, device)
    u_np = u.detach().cpu().numpy().reshape(-1)
    v_np = v.detach().cpu().numpy().reshape(-1)
    p_np = p.detach().cpu().numpy().reshape(-1)
    speed = np.sqrt(u_np**2 + v_np**2)
    return pd.DataFrame(
        {
            "s": xys[:, 2],
            "x": xys[:, 0],
            "y": xys[:, 1],
            "u_pred": u_np,
            "v_pred": v_np,
            "speed_pred": speed,
            "p_pred": p_np,
        }
    )


@torch.no_grad()
def evaluate_on_heldout_csv(
    model: ParamStenosisPINN,
    frames: Dict[str, pd.DataFrame],
    scalers: Dict[str, Any],
    device: torch.device,
) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    tv = frames["test_velocity"]
    if not tv.empty:
        xys = tv[["x", "y", "s"]].to_numpy(dtype=np.float64)
        u, v, _ = predict_phys_from_phys(model, to_tensor(xys, device), scalers, device)
        u_pred = u.detach().cpu().numpy().reshape(-1)
        u_true = tv["u"].to_numpy(dtype=np.float64)
        metrics["heldout_u_mse"] = float(np.mean((u_pred - u_true) ** 2))
        metrics["heldout_u_rmse"] = float(np.sqrt(metrics["heldout_u_mse"]))
        metrics["heldout_u_rel_l2"] = float(np.linalg.norm(u_pred - u_true) / (np.linalg.norm(u_true) + 1.0e-12))
        if "v" in tv.columns:
            v_pred = v.detach().cpu().numpy().reshape(-1)
            v_true = tv["v"].to_numpy(dtype=np.float64)
            metrics["heldout_v_mse"] = float(np.mean((v_pred - v_true) ** 2))
            metrics["heldout_v_rmse"] = float(np.sqrt(metrics["heldout_v_mse"]))
            metrics["heldout_v_rel_l2"] = float(np.linalg.norm(v_pred - v_true) / (np.linalg.norm(v_true) + 1.0e-12))

    tp = frames["test_pressure"]
    if not tp.empty:
        xys = tp[["x", "y", "s"]].to_numpy(dtype=np.float64)
        _, _, p = predict_phys_from_phys(model, to_tensor(xys, device), scalers, device)
        p_pred = p.detach().cpu().numpy().reshape(-1)
        p_true = tp["p"].to_numpy(dtype=np.float64)
        metrics["heldout_p_mse"] = float(np.mean((p_pred - p_true) ** 2))
        metrics["heldout_p_rmse"] = float(np.sqrt(metrics["heldout_p_mse"]))
        metrics["heldout_p_rel_l2"] = float(np.linalg.norm(p_pred - p_true) / (np.linalg.norm(p_true) + 1.0e-12))

    return metrics


def save_prediction_npz(pred: pd.DataFrame, cfg: Dict[str, Any], out_dir: Path) -> None:
    nx, ny = int(cfg["prediction"]["pred_nx"]), int(cfg["prediction"]["pred_ny"])
    arrays = {
        "s": pred["s"].to_numpy().reshape(ny, nx),
        "x": pred["x"].to_numpy().reshape(ny, nx),
        "y": pred["y"].to_numpy().reshape(ny, nx),
        "u": pred["u_pred"].to_numpy().reshape(ny, nx),
        "v": pred["v_pred"].to_numpy().reshape(ny, nx),
        "speed": pred["speed_pred"].to_numpy().reshape(ny, nx),
        "p": pred["p_pred"].to_numpy().reshape(ny, nx),
    }
    np.savez_compressed(out_dir / f"prediction_fields_s{cfg['data']['predict_severity']}.npz", **arrays)


def plot_contours(pred: pd.DataFrame, cfg: Dict[str, Any], out_dir: Path) -> None:
    nx, ny = int(cfg["prediction"]["pred_nx"]), int(cfg["prediction"]["pred_ny"])
    X = pred["x"].to_numpy().reshape(ny, nx)
    Y = pred["y"].to_numpy().reshape(ny, nx)
    U = pred["u_pred"].to_numpy().reshape(ny, nx)
    V = pred["v_pred"].to_numpy().reshape(ny, nx)
    Speed = pred["speed_pred"].to_numpy().reshape(ny, nx)
    P = pred["p_pred"].to_numpy().reshape(ny, nx)
    s = cfg["data"]["predict_severity"]

    fields = [
        (U, "u prediction [m/s]", f"u_contour_s{s}.png", f"Predicted axial velocity u, s={s}"),
        (V, "v prediction [m/s]", f"v_contour_s{s}.png", f"Predicted transverse velocity v, s={s}"),
        (Speed, "speed [m/s]", f"speed_contour_s{s}.png", f"Predicted velocity magnitude, s={s}"),
        (P, "p prediction", f"p_contour_s{s}.png", f"Predicted pressure p, s={s}"),
    ]
    for field, label, filename, title in fields:
        plt.figure(figsize=(12, 3.2))
        c = plt.contourf(X, Y, field, cmap="rainbow", levels=40)
        plt.colorbar(c, label=label)
        plt.xlabel("x [m]")
        plt.ylabel("y [m]")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(out_dir / filename, dpi=200)
        plt.close()


def plot_loss(history: pd.DataFrame, out_dir: Path) -> None:
    if history.empty:
        return
    adam = history[history["stage"] == "adam"]
    if adam.empty:
        return
    plt.figure(figsize=(8, 4.8))
    for col in [
        "loss",
        "loss_supervised_u",
        "loss_supervised_p",
        "loss_continuity",
        "loss_momentum_x",
        "loss_momentum_y",
        "loss_inlet",
        "loss_outlet",
        "loss_wall",
    ]:
        if col in adam.columns:
            plt.semilogy(adam["epoch"], adam[col], label=col.replace("loss_", ""))
    plt.xlabel("Adam epoch")
    plt.ylabel("loss")
    plt.title("Training loss components")
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "training_loss.png", dpi=200)
    plt.close()


def plot_heldout_comparisons(
    model: ParamStenosisPINN,
    frames: Dict[str, pd.DataFrame],
    scalers: Dict[str, Any],
    cfg: Dict[str, Any],
    device: torch.device,
    out_dir: Path,
) -> None:
    s = cfg["data"]["predict_severity"]
    tv = frames["test_velocity"]
    if not tv.empty:
        unique_x = np.sort(tv["x"].unique())
        ncols = min(4, len(unique_x))
        nrows = int(np.ceil(len(unique_x) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows), squeeze=False)
        for ax, xval in zip(axes.reshape(-1), unique_x):
            g = tv[np.isclose(tv["x"], xval)].sort_values("y")
            xys = g[["x", "y", "s"]].to_numpy(dtype=np.float64)
            with torch.no_grad():
                u, _, _ = predict_phys_from_phys(model, to_tensor(xys, device), scalers, device)
            pred_u = u.detach().cpu().numpy().reshape(-1)
            ax.plot(g["u"], g["y"], "o", markersize=2, label="benchmark")
            ax.plot(pred_u, g["y"], "-", linewidth=1.5, label="prediction")
            ax.set_title(f"x={xval:.5f} m")
            ax.set_xlabel("u [m/s]")
            ax.set_ylabel("y [m]")
        for ax in axes.reshape(-1)[len(unique_x):]:
            ax.axis("off")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2)
        fig.suptitle(f"Held-out velocity profiles, s={s}", y=1.02)
        fig.tight_layout()
        fig.savefig(out_dir / f"u_profiles_comparison_s{s}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    tp = frames["test_pressure"]
    if not tp.empty:
        g = tp.sort_values("x")
        xys = g[["x", "y", "s"]].to_numpy(dtype=np.float64)
        with torch.no_grad():
            _, _, p = predict_phys_from_phys(model, to_tensor(xys, device), scalers, device)
        pred_p = p.detach().cpu().numpy().reshape(-1)
        plt.figure(figsize=(7, 4))
        plt.plot(g["x"], g["p"], "o", label="benchmark")
        plt.plot(g["x"], pred_p, "-", label="prediction")
        plt.xlabel("x [m]")
        plt.ylabel("p")
        plt.title(f"Held-out pressure, s={s}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / f"p_comparison_s{s}.png", dpi=200)
        plt.close()


def save_flux_profile(pred: pd.DataFrame, cfg: Dict[str, Any], out_dir: Path) -> None:
    """Save a 2D flux diagnostic: integral of u dy at each x station."""
    rows = []
    for xval, group in pred.groupby("x", sort=True):
        g = group.sort_values("y")
        flux = float(np.trapz(g["u_pred"].to_numpy(), g["y"].to_numpy()))
        rows.append({"x": float(xval), "flux_2d": flux, "u_max": float(g["u_pred"].max()), "u_mean": float(g["u_pred"].mean())})
    df = pd.DataFrame(rows)
    s = cfg["data"]["predict_severity"]
    df.to_csv(out_dir / f"flux_profile_s{s}.csv", index=False)

    plt.figure(figsize=(7, 4))
    plt.plot(df["x"], df["flux_2d"], "-")
    plt.xlabel("x [m]")
    plt.ylabel("2D flux ∫u dy")
    plt.title(f"Flux conservation check, s={s}")
    plt.tight_layout()
    plt.savefig(out_dir / f"flux_profile_s{s}.png", dpi=200)
    plt.close()


def prediction_summary(pred: pd.DataFrame, metrics: Dict[str, float], cfg: Dict[str, Any], scalers: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "predict_severity": cfg["data"]["predict_severity"],
        "rows": int(len(pred)),
        "u_min": float(pred["u_pred"].min()),
        "u_max": float(pred["u_pred"].max()),
        "v_min": float(pred["v_pred"].min()),
        "v_max": float(pred["v_pred"].max()),
        "p_min": float(pred["p_pred"].min()),
        "p_max": float(pred["p_pred"].max()),
        "speed_max": float(pred["speed_pred"].max()),
        "inlet_u_max_used": float(scalers.get("inlet_u_max", 0.0)),
        "heldout_metrics": metrics,
    }


def run_training(config_path: str | Path, device_arg: str | None = None) -> Path:
    cfg = load_config(config_path)
    set_seed(int(cfg["training"]["seed"]))

    output_dir = Path(cfg["data"]["output_dir"])
    if not output_dir.is_absolute():
        output_dir = Path(__file__).resolve().parent / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(device_arg if device_arg else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")
    print(f"Training severities: {cfg['data']['train_severities']}")
    print(f"Held-out/prediction severity: {cfg['data']['predict_severity']}")
    print(f"Saving outputs to: {output_dir.resolve()}")

    tensors, scalers, frames = prepare_data(cfg, device)
    print(f"Velocity train rows: {len(frames['train_velocity'])}")
    print(f"Pressure train rows: {len(frames['train_pressure'])}")
    print(f"Velocity held-out rows at s={cfg['data']['predict_severity']}: {len(frames['test_velocity'])}")
    print(f"Pressure held-out rows at s={cfg['data']['predict_severity']}: {len(frames['test_pressure'])}")
    print(f"Inlet u_max used for parabolic BC: {scalers['inlet_u_max']:.6e}")

    model = ParamStenosisPINN(
        hidden=int(cfg["model"]["hidden"]),
        depth=int(cfg["model"]["depth"]),
        activation=str(cfg["model"]["activation"]),
    ).to(device)

    history = train_model(model, tensors, scalers, cfg, device)
    metrics = evaluate_on_heldout_csv(model, frames, scalers, device)
    if metrics:
        print("Held-out metrics:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.6e}")

    pred = predict_dataframe(model, cfg, scalers, device)

    s = cfg["data"]["predict_severity"]
    pred_path = output_dir / f"predicted_s{s}_grid.csv"
    pred.to_csv(pred_path, index=False)
    save_prediction_npz(pred, cfg, output_dir)
    history.to_csv(output_dir / "loss_history.csv", index=False)
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(output_dir / "scalers.json", "w", encoding="utf-8") as f:
        json.dump(scalers, f, indent=2)
    summary = prediction_summary(pred, metrics, cfg, scalers)
    with open(output_dir / "prediction_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    save_yaml(cfg, output_dir / "config_used.yaml")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "scalers": scalers,
            "metrics": metrics,
        },
        output_dir / "param_pinn_checkpoint.pt",
    )

    if bool(cfg["prediction"].get("make_plots", True)):
        plot_contours(pred, cfg, output_dir)
        plot_loss(history, output_dir)
        plot_heldout_comparisons(model, frames, scalers, cfg, device, output_dir)
        save_flux_profile(pred, cfg, output_dir)

    print(f"Saved prediction grid to: {pred_path}")
    print(f"Saved checkpoint and diagnostics to: {output_dir.resolve()}")
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train parametrized supervised + Navier-Stokes PINN for stenosis flow.")
    parser.add_argument("--config", default="configs.yaml", help="Path to YAML configuration file.")
    parser.add_argument("--device", default=None, help="Optional device override, e.g. cpu or cuda.")
    parser.add_argument("--quick", action="store_true", help="Debug mode: 5 Adam epochs, 0 LBFGS steps, fewer PINN points.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.quick:
        run_training(args.config, device_arg=args.device)
        return

    # Quick mode writes a temporary config beside the requested config and runs a short syntax/data-flow check.
    cfg = load_config(args.config)
    cfg["training"]["adam_epochs"] = 5
    cfg["training"]["lbfgs_steps"] = 0
    cfg["training"]["print_every"] = 1
    cfg["physics"]["n_interior"] = min(64, int(cfg["physics"]["n_interior"]))
    cfg["physics"]["n_inlet"] = min(32, int(cfg["physics"]["n_inlet"]))
    cfg["physics"]["n_outlet"] = min(32, int(cfg["physics"]["n_outlet"]))
    cfg["physics"]["n_wall"] = min(32, int(cfg["physics"]["n_wall"]))
    tmp_path = Path(args.config).with_name("_quick_config.yaml")
    save_yaml(cfg, tmp_path)
    try:
        run_training(tmp_path, device_arg=args.device)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


if __name__ == "__main__":
    main()
