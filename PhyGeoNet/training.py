from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import yaml

from models import (
    build_dataloader_from_config,
    build_mesh_from_config,
    build_model_from_config,
    to4DTensor,
)


def load_config(config_path: str | Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def set_random_seed(seed: int | None):
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dfdx(f, dydeta, dydxi, Jinv, h: float):
    dfdxi_internal = (-f[:, :, :, 4:] + 8 * f[:, :, :, 3:-1] - 8 * f[:, :, :, 1:-3] + f[:, :, :, 0:-4]) / 12 / h
    dfdxi_left = (-11 * f[:, :, :, 0:-3] + 18 * f[:, :, :, 1:-2] - 9 * f[:, :, :, 2:-1] + 2 * f[:, :, :, 3:]) / 6 / h
    dfdxi_right = (11 * f[:, :, :, 3:] - 18 * f[:, :, :, 2:-1] + 9 * f[:, :, :, 1:-2] - 2 * f[:, :, :, 0:-3]) / 6 / h
    dfdxi = torch.cat((dfdxi_left[:, :, :, 0:2], dfdxi_internal, dfdxi_right[:, :, :, -2:]), 3)
    dfdeta_internal = (-f[:, :, 4:, :] + 8 * f[:, :, 3:-1, :] - 8 * f[:, :, 1:-3, :] + f[:, :, 0:-4, :]) / 12 / h
    dfdeta_low = (-11 * f[:, :, 0:-3, :] + 18 * f[:, :, 1:-2, :] - 9 * f[:, :, 2:-1, :] + 2 * f[:, :, 3:, :]) / 6 / h
    dfdeta_up = (11 * f[:, :, 3:, :] - 18 * f[:, :, 2:-1, :] + 9 * f[:, :, 1:-2, :] - 2 * f[:, :, 0:-3, :]) / 6 / h
    dfdeta = torch.cat((dfdeta_low[:, :, 0:2, :], dfdeta_internal, dfdeta_up[:, :, -2:, :]), 2)
    return Jinv * (dfdxi * dydeta - dfdeta * dydxi)


def dfdy(f, dxdxi, dxdeta, Jinv, h: float):
    dfdxi_internal = (-f[:, :, :, 4:] + 8 * f[:, :, :, 3:-1] - 8 * f[:, :, :, 1:-3] + f[:, :, :, 0:-4]) / 12 / h
    dfdxi_left = (-11 * f[:, :, :, 0:-3] + 18 * f[:, :, :, 1:-2] - 9 * f[:, :, :, 2:-1] + 2 * f[:, :, :, 3:]) / 6 / h
    dfdxi_right = (11 * f[:, :, :, 3:] - 18 * f[:, :, :, 2:-1] + 9 * f[:, :, :, 1:-2] - 2 * f[:, :, :, 0:-3]) / 6 / h
    dfdxi = torch.cat((dfdxi_left[:, :, :, 0:2], dfdxi_internal, dfdxi_right[:, :, :, -2:]), 3)
    dfdeta_internal = (-f[:, :, 4:, :] + 8 * f[:, :, 3:-1, :] - 8 * f[:, :, 1:-3, :] + f[:, :, 0:-4, :]) / 12 / h
    dfdeta_low = (-11 * f[:, :, 0:-3, :] + 18 * f[:, :, 1:-2, :] - 9 * f[:, :, 2:-1, :] + 2 * f[:, :, 3:, :]) / 6 / h
    dfdeta_up = (11 * f[:, :, 3:, :] - 18 * f[:, :, 2:-1, :] + 9 * f[:, :, 1:-2, :] - 2 * f[:, :, 0:-3, :]) / 6 / h
    dfdeta = torch.cat((dfdeta_low[:, :, 0:2, :], dfdeta_internal, dfdeta_up[:, :, -2:, :]), 2)
    return Jinv * (dfdeta * dxdxi - dfdxi * dxdeta)


def normalized_mse(pred, target, scale):
    if not torch.is_tensor(scale):
        scale = torch.as_tensor(scale, dtype=pred.dtype, device=pred.device)
    scale = torch.clamp(scale.to(dtype=pred.dtype, device=pred.device), min=1.0e-12)
    return torch.mean(((pred - target) / scale) ** 2)


def flow_radius_from_coord(coord):
    return torch.amax(torch.abs(coord[:, 1, :, :]), dim=1).clamp_min(1.0e-12)


def parabolic_flux_target_u(coord, mean_u):
    y = coord[:, 1, :, :]
    R = flow_radius_from_coord(coord)[:, None, :]
    R_in = R[:, :, 0:1]
    mean_u_x = mean_u * R_in / R
    umax_x = 1.5 * mean_u_x
    target = umax_x * (1.0 - (y / R) ** 2)
    return torch.clamp(target, min=0.0)


def compute_flux_torch(outputU, coord):
    return torch.trapezoid(outputU[:, 0, :, :], coord[:, 1, :, :], dim=1)


def reference_flux(coord, mean_u):
    R = flow_radius_from_coord(coord)
    return (2.0 * R[:, 0] * mean_u).clamp_min(1.0e-12)


def make_cfd_interpolator(config: dict):
    y_values = np.asarray(config["cfd_profile"]["y_values"], dtype=np.float64)
    u_values = np.asarray(config["cfd_profile"]["u_values"], dtype=np.float64)
    sort_idx = np.argsort(y_values)
    y_values = y_values[sort_idx]
    u_values = u_values[sort_idx]
    return interp1d(
        y_values,
        u_values,
        kind="linear",
        bounds_error=False,
        fill_value=(u_values[0], u_values[-1]),
    ), y_values, u_values


def cfd_profile_target_at_column(coord, k_pad, q_ref, cs_cfd):
    y_col = coord[:, 1, :, k_pad]
    cfd_np = cs_cfd(y_col.detach().cpu().numpy())
    cfd = torch.as_tensor(cfd_np, dtype=coord.dtype, device=coord.device)
    cfd = torch.clamp(cfd, min=0.0)
    q_cfd = torch.trapezoid(cfd, y_col, dim=1).abs().clamp_min(1.0e-12)
    return cfd * (q_ref / q_cfd)[:, None]


def apply_hard_bcs(output, coord, pad_single_side: int, mean_u: float):
    output_pad = F.pad(output, [pad_single_side, pad_single_side, pad_single_side, pad_single_side], value=0.0)
    outputU = output_pad[:, 0, :, :].reshape(output_pad.shape[0], 1, output_pad.shape[2], output_pad.shape[3])
    outputV = output_pad[:, 1, :, :].reshape(output_pad.shape[0], 1, output_pad.shape[2], output_pad.shape[3])
    outputP = output_pad[:, 2, :, :].reshape(output_pad.shape[0], 1, output_pad.shape[2], output_pad.shape[3])

    target_u_full = parabolic_flux_target_u(coord, mean_u)
    ny = coord.shape[2]
    nx = coord.shape[3]

    for j in range(output.shape[0]):
        inlet_profile = target_u_full[j, pad_single_side:-pad_single_side, 0].reshape(ny - 2 * pad_single_side, 1)
        outputU[j, 0, pad_single_side:-pad_single_side, 0:pad_single_side] = inlet_profile
        outputV[j, 0, pad_single_side:-pad_single_side, 0:pad_single_side] = 0
        outputP[j, 0, pad_single_side:-pad_single_side, 0:pad_single_side] = output[j, 2, :, 0].reshape(ny - 2 * pad_single_side, 1)

        outputU[j, 0, pad_single_side:-pad_single_side, -pad_single_side:] = output[j, 0, :, -1].reshape(ny - 2 * pad_single_side, 1)
        outputV[j, 0, pad_single_side:-pad_single_side, -pad_single_side:] = output[j, 1, :, -1].reshape(ny - 2 * pad_single_side, 1)
        outputP[j, 0, pad_single_side:-pad_single_side, -pad_single_side:] = 0

        outputU[j, 0, :pad_single_side, pad_single_side:-pad_single_side] = 0
        outputV[j, 0, :pad_single_side, pad_single_side:-pad_single_side] = 0
        outputP[j, 0, :pad_single_side, pad_single_side:-pad_single_side] = output[j, 2, 0, :].reshape(1, nx - 2 * pad_single_side)

        outputU[j, 0, -pad_single_side:, pad_single_side:-pad_single_side] = 0
        outputV[j, 0, -pad_single_side:, pad_single_side:-pad_single_side] = 0
        outputP[j, 0, -pad_single_side:, pad_single_side:-pad_single_side] = output[j, 2, -1, :].reshape(1, nx - 2 * pad_single_side)

        outputU[j, 0, 0, 0] = outputU[j, 0, 1, 0]
        outputU[j, 0, -1, 0] = outputU[j, 0, -2, 0]
        outputV[j, 0, 0, 0] = outputV[j, 0, 1, 0]
        outputV[j, 0, -1, 0] = outputV[j, 0, -2, 0]
        outputP[j, 0, 0, 0] = outputP[j, 0, 1, 0]
        outputP[j, 0, -1, 0] = outputP[j, 0, -2, 0]

    return outputU, outputV, outputP, target_u_full


def save_raw_cfd_plot(output_dir: Path, config: dict, cs_cfd, y_values, u_values):
    new_y_values = np.linspace(float(y_values.min()), float(y_values.max()), 200)
    new_u_values = cs_cfd(new_y_values)
    plt.figure(figsize=(6, 4))
    plt.scatter(y_values, u_values, label="raw CFD data")
    plt.plot(new_y_values, new_u_values, label="raw CFD interpolation", linestyle="--")
    plt.xlabel("Y (m)")
    plt.ylabel("U (m/s)")
    plt.title("Raw CFD line data kept for optional comparison")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "raw_cfd_profile.png", dpi=200)
    plt.close()


def append_training_log(log_path: Path, row: Dict):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def prepare_training(config: dict):
    output_dir = Path(config.get("output_dir", "predictions"))
    output_dir.mkdir(parents=True, exist_ok=True)
    set_random_seed(config.get("random_seed"))
    device = resolve_device(config.get("device", "auto"))
    mesh = build_mesh_from_config(config, output_dir=output_dir)
    training_data_loader = build_dataloader_from_config(config, mesh)
    model = build_model_from_config(config, device=device)
    optimizer = optim.Adam(model.parameters(), lr=float(config["training"].get("learning_rate", 1e-3)))
    criterion = nn.MSELoss()
    return output_dir, device, mesh, training_data_loader, model, optimizer, criterion


def train(config_path: str | Path = "configs.yaml"):
    config_path = Path(config_path)
    config = load_config(config_path)
    output_dir_cfg = Path(config.get("output_dir", "predictions"))
    if not output_dir_cfg.is_absolute():
        config["output_dir"] = str(config_path.parent / output_dir_cfg)
    output_dir, device, mesh, training_data_loader, model, optimizer, criterion = prepare_training(config)
    with open(output_dir / "config_used.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    cs_cfd, y_values, u_values = make_cfd_interpolator(config)
    save_raw_cfd_plot(output_dir, config, cs_cfd, y_values, u_values)

    mesh_cfg = config["mesh"]
    physics_cfg = config["physics"]
    train_cfg = config["training"]

    h = float(mesh_cfg.get("h", 1.0 / (int(mesh_cfg["nx"]) - 1)))
    nx = int(mesh_cfg["nx"])
    rho = float(physics_cfg["rho"])
    nu = float(physics_cfg["nu"])
    mean_inlet_velocity = float(physics_cfg["mean_inlet_velocity"])

    n_epochs = int(train_cfg["epochs"])
    pad_single_side = int(train_cfg.get("pad_single_side", 1))
    supervised_x_location = float(train_cfg.get("supervised_x_location", mesh_cfg["x_center"]))
    x_center = float(mesh_cfg["x_center"])
    half_width = float(mesh_cfg["half_width"])

    lambda_sup_center = float(train_cfg["lambda_sup_center"])
    lambda_accel_region = float(train_cfg["lambda_accel_region"])
    lambda_flux = float(train_cfg["lambda_flux"])
    lambda_cfd_profile = float(train_cfg.get("lambda_cfd_profile", 0.0))
    lambda_continuity = float(train_cfg.get("lambda_continuity", 10.0))
    warmup_epochs = int(train_cfg.get("warmup_epochs", 0))
    warmup_multiplier = float(train_cfg.get("warmup_multiplier", 1.0))
    log_interval = int(train_cfg.get("log_interval", 500))

    checkpoint_path = output_dir / train_cfg.get("checkpoint_name", "full_checkpoint_flux_corrected.pth")
    log_path = output_dir / train_cfg.get("training_log_name", "training_log.csv")

    resume_from = train_cfg.get("resume_from_checkpoint")
    start_epoch = 0
    if resume_from:
        resume_path = Path(resume_from)
        if not resume_path.is_absolute():
            resume_path = output_dir / resume_path
        checkpoint_loaded = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint_loaded["model_state_dict"])
        if "optimizer_state_dict" in checkpoint_loaded:
            optimizer.load_state_dict(checkpoint_loaded["optimizer_state_dict"])
        start_epoch = int(checkpoint_loaded.get("epoch", 0))
        print(f"Resumed from {resume_path} at epoch {start_epoch}")

    print(f"Using device: {device}")
    print(f"Saving training outputs to: {output_dir.resolve()}")

    for epoch in range(start_epoch, n_epochs):
        x_res = 0.0
        y_res = 0.0
        m_res = 0.0
        sup_center_res = 0.0
        accel_region_res = 0.0
        flux_res = 0.0
        cfd_res = 0.0
        weighted_total = 0.0

        for _, batch in enumerate(training_data_loader):
            [
                JJInv,
                coord,
                xi,
                eta,
                J,
                Jinv,
                dxdxi,
                dydxi,
                dxdeta,
                dydeta,
                Utrue,
                Vtrue,
                Ptrue,
            ] = to4DTensor(batch, device)

            optimizer.zero_grad()
            output = model(coord)
            outputU, outputV, outputP, target_u_full = apply_hard_bcs(
                output, coord, pad_single_side, mean_inlet_velocity
            )

            x_line = coord[0, 0, coord.shape[2] // 2, :]
            k_center = int(torch.argmin(torch.abs(x_line - supervised_x_location)).item())

            stenosis_cols = torch.where(torch.abs(x_line - x_center) <= half_width)[0]
            stenosis_cols = stenosis_cols[(stenosis_cols >= pad_single_side) & (stenosis_cols < nx - pad_single_side)]
            if stenosis_cols.numel() == 0:
                stenosis_cols = torch.tensor([k_center], dtype=torch.long, device=x_line.device)

            u_scale = torch.as_tensor(abs(mean_inlet_velocity), dtype=output.dtype, device=output.device).clamp_min(1.0e-12)

            pred_center = outputU[:, 0, pad_single_side:-pad_single_side, k_center]
            target_center = target_u_full[:, pad_single_side:-pad_single_side, k_center]
            loss_sup_center = normalized_mse(pred_center, target_center, u_scale)

            pred_region = outputU[:, 0, pad_single_side:-pad_single_side, stenosis_cols]
            target_region = target_u_full[:, pad_single_side:-pad_single_side, stenosis_cols]
            loss_accel_region = normalized_mse(pred_region, target_region, u_scale)

            Q = compute_flux_torch(outputU, coord)
            Q_ref = reference_flux(coord, mean_inlet_velocity)
            loss_flux = torch.mean(((Q[:, pad_single_side:-pad_single_side] - Q_ref[:, None]) / Q_ref[:, None]) ** 2)

            if lambda_cfd_profile > 0.0:
                target_cfd = cfd_profile_target_at_column(coord, k_center, Q_ref, cs_cfd)
                loss_cfd_profile = normalized_mse(outputU[:, 0, :, k_center], target_cfd, u_scale)
            else:
                loss_cfd_profile = torch.zeros((), dtype=output.dtype, device=output.device)

            current_multiplier = warmup_multiplier if epoch < warmup_epochs else 1.0

            dudx = dfdx(outputU, dydeta, dydxi, Jinv, h)
            dudy = dfdy(outputU, dxdxi, dxdeta, Jinv, h)
            dvdx = dfdx(outputV, dydeta, dydxi, Jinv, h)
            dvdy = dfdy(outputV, dxdxi, dxdeta, Jinv, h)
            dpdx = dfdx(outputP, dydeta, dydxi, Jinv, h)
            dpdy = dfdy(outputP, dxdxi, dxdeta, Jinv, h)

            d2udx2 = dfdx(dudx, dydeta, dydxi, Jinv, h)
            d2udy2 = dfdy(dudy, dxdxi, dxdeta, Jinv, h)
            d2vdx2 = dfdx(dvdx, dydeta, dydxi, Jinv, h)
            d2vdy2 = dfdy(dvdy, dxdxi, dxdeta, Jinv, h)

            continuity = dudx + dvdy
            momentumX = outputU * dudx + outputV * dudy
            forceX = -(1 / rho) * dpdx + nu * (d2udx2 + d2udy2)
            Xresidual = momentumX - forceX

            momentumY = outputU * dvdx + outputV * dvdy
            forceY = -(1 / rho) * dpdy + nu * (d2vdx2 + d2vdy2)
            Yresidual = momentumY - forceY

            interior = (slice(None), slice(None), slice(1, -1), slice(1, -1))
            Xresidual_int = Xresidual[interior]
            Yresidual_int = Yresidual[interior]
            continuity_int = continuity[interior]

            loss_x = criterion(Xresidual_int, torch.zeros_like(Xresidual_int))
            loss_y = criterion(Yresidual_int, torch.zeros_like(Yresidual_int))
            loss_m = criterion(continuity_int, torch.zeros_like(continuity_int))

            loss = (
                loss_x
                + loss_y
                + lambda_continuity * loss_m
                + current_multiplier * lambda_sup_center * loss_sup_center
                + current_multiplier * lambda_accel_region * loss_accel_region
                + current_multiplier * lambda_flux * loss_flux
                + lambda_cfd_profile * loss_cfd_profile
            )

            loss.backward()
            optimizer.step()

            x_res += loss_x.item()
            y_res += loss_y.item()
            m_res += loss_m.item()
            sup_center_res += loss_sup_center.item()
            accel_region_res += loss_accel_region.item()
            flux_res += loss_flux.item()
            cfd_res += loss_cfd_profile.item()
            weighted_total += loss.item()

        should_log = epoch == 0 or (epoch + 1) % log_interval == 0 or (epoch + 1) == n_epochs
        if should_log:
            denom = len(training_data_loader)
            with torch.no_grad():
                R = flow_radius_from_coord(coord)
                throat_idx = int(torch.argmin(R[0]).item())
                inlet_target_max = float(target_u_full[0, :, 0].max().detach().cpu())
                throat_target_max = float(target_u_full[0, :, throat_idx].max().detach().cpu())
                throat_pred_max = float(outputU[0, 0, :, throat_idx].max().detach().cpu())

            row = {
                "epoch": epoch + 1,
                "x_res_loss": x_res / denom,
                "y_res_loss": y_res / denom,
                "m_res_loss": m_res / denom,
                "sup_center_normalized_loss": sup_center_res / denom,
                "accel_region_normalized_loss": accel_region_res / denom,
                "flux_normalized_loss": flux_res / denom,
                "cfd_profile_normalized_loss": cfd_res / denom,
                "supervision_multiplier": current_multiplier,
                "weighted_total_loss": weighted_total / denom,
                "target_max_u_inlet": inlet_target_max,
                "target_max_u_throat": throat_target_max,
                "predicted_max_u_throat": throat_pred_max,
            }
            append_training_log(log_path, row)

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch + 1,
                "residuals": [x_res, y_res, m_res],
                "supervised_center_residual": sup_center_res,
                "acceleration_region_residual": accel_region_res,
                "flux_residual": flux_res,
                "lambda_sup_center": lambda_sup_center,
                "lambda_accel_region": lambda_accel_region,
                "lambda_flux": lambda_flux,
                "mean_inlet_velocity": mean_inlet_velocity,
                "supervised_x_location": supervised_x_location,
                "checkpoint_note": "flux-corrected soft supervision with parabolic inlet and stenosis acceleration target",
                "config": config,
            }
            torch.save(checkpoint, checkpoint_path)

            if bool(train_cfg.get("save_epoch_checkpoints", False)):
                torch.save(checkpoint, output_dir / f"checkpoint_epoch_{epoch + 1:06d}.pth")

            print(f"Epoch {epoch + 1}")
            print(f"xRes Loss is {row['x_res_loss']}")
            print(f"yRes Loss is {row['y_res_loss']}")
            print(f"mRes Loss is {row['m_res_loss']}")
            print(f"sup center normalized Loss is {row['sup_center_normalized_loss']}")
            print(f"accel region normalized Loss is {row['accel_region_normalized_loss']}")
            print(f"flux normalized Loss is {row['flux_normalized_loss']}")
            print(f"cfd profile normalized Loss is {row['cfd_profile_normalized_loss']}")
            print(f"current supervision multiplier is {row['supervision_multiplier']}")
            print(f"Weighted Total Loss is {row['weighted_total_loss']}")
            print(f"target max U inlet/throat = {inlet_target_max} {throat_target_max}")
            print(f"predicted max U at throat = {throat_pred_max}")
            print(f"Full checkpoint saved to {checkpoint_path}")

    return checkpoint_path


parser = argparse.ArgumentParser(description="Train flux-corrected PhyGeoNet model.")
parser.add_argument("--config", default="configs.yaml", help="Path to configs.yaml")
args = parser.parse_args()
train(args.config)
