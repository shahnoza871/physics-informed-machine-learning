from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from models import (
    build_dataloader_from_config,
    build_mesh_from_config,
    build_model_from_config,
    to4DTensor,
)
from training import (
    apply_hard_bcs,
    compute_flux_torch,
    flow_radius_from_coord,
    load_config,
    make_cfd_interpolator,
    reference_flux,
    resolve_device,
)


def save_contour(path: Path, x, y, data, title: str, colorbar_label: str):
    plt.figure(figsize=(40, 4))
    contour_filled = plt.contourf(x, y, data, levels=40)
    cbar = plt.colorbar(contour_filled)
    cbar.set_label(colorbar_label)
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def write_csv(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def run_prediction(config_path: str | Path = "configs.yaml"):
    config_path = Path(config_path)
    config = load_config(config_path)
    output_dir_cfg = Path(config.get("output_dir", "predictions"))
    if not output_dir_cfg.is_absolute():
        config["output_dir"] = str(config_path.parent / output_dir_cfg)
    output_dir = Path(config.get("output_dir", "predictions"))
    output_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(config.get("device", "auto"))
    mesh = build_mesh_from_config(config, output_dir=output_dir)
    data_loader = build_dataloader_from_config(config, mesh)
    model = build_model_from_config(config, device=device)

    pred_cfg = config.get("prediction", {})
    checkpoint_name = pred_cfg.get("checkpoint_name") or config["training"].get("checkpoint_name", "full_checkpoint_flux_corrected.pth")
    checkpoint_path = output_dir / checkpoint_name
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Run training.py first or update prediction.checkpoint_name in configs.yaml."
        )

    checkpoint_loaded = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint_loaded["model_state_dict"])
    model.eval()

    pad_single_side = int(config["training"].get("pad_single_side", 1))
    mean_inlet_velocity = float(config["physics"]["mean_inlet_velocity"])
    x_center = float(config["mesh"]["x_center"])
    half_width = float(config["mesh"]["half_width"])

    cs_cfd, _, _ = make_cfd_interpolator(config)

    last = None
    with torch.no_grad():
        for _, batch in enumerate(data_loader):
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
            output = model(coord)
            outputU, outputV, outputP, target_u_full = apply_hard_bcs(
                output, coord, pad_single_side, mean_inlet_velocity
            )
            last = coord, outputU, outputV, outputP, target_u_full

    if last is None:
        raise RuntimeError("No batches were produced by the data loader.")

    coord, outputU, outputV, outputP, target_u_full = last
    Vmagnitude = torch.sqrt(outputU[0, 0, :, :] ** 2 + outputV[0, 0, :, :] ** 2)
    Q_pred = compute_flux_torch(outputU, coord)
    Q_target = reference_flux(coord, mean_inlet_velocity)
    x_mid = coord[0, 0, coord.shape[2] // 2, :]
    R = flow_radius_from_coord(coord)
    throat_idx = int(torch.argmin(R[0]).item())
    stenosis_mask = torch.abs(x_mid - x_center) <= half_width

    x_np = coord[0, 0, :, :].detach().cpu().numpy()
    y_np = coord[0, 1, :, :].detach().cpu().numpy()
    u_np = outputU[0, 0, :, :].detach().cpu().numpy()
    v_np = outputV[0, 0, :, :].detach().cpu().numpy()
    p_np = outputP[0, 0, :, :].detach().cpu().numpy()
    vm_np = Vmagnitude.detach().cpu().numpy()
    target_u_np = target_u_full[0].detach().cpu().numpy()
    x_mid_np = x_mid.detach().cpu().numpy()
    R_np = R[0].detach().cpu().numpy()
    Q_pred_np = Q_pred[0].detach().cpu().numpy()
    Q_target_value = float(Q_target[0].detach().cpu())
    pred_max_u_np = outputU[0, 0].max(dim=0).values.detach().cpu().numpy()
    target_max_u_np = target_u_full[0].max(dim=0).values.detach().cpu().numpy()

    fields_npz = output_dir / pred_cfg.get("fields_npz_name", "prediction_fields.npz")
    np.savez_compressed(
        fields_npz,
        x=x_np,
        y=y_np,
        u=u_np,
        v=v_np,
        p=p_np,
        velocity_magnitude=vm_np,
        target_u=target_u_np,
        x_mid=x_mid_np,
        radius=R_np,
        flux_pred=Q_pred_np,
        flux_target=np.full_like(Q_pred_np, Q_target_value),
    )

    flux_rows = zip(
        x_mid_np.tolist(),
        Q_pred_np.tolist(),
        np.full_like(Q_pred_np, Q_target_value).tolist(),
        R_np.tolist(),
        pred_max_u_np.tolist(),
        target_max_u_np.tolist(),
    )
    write_csv(
        output_dir / pred_cfg.get("flux_csv_name", "flux_profile.csv"),
        ["x", "Q_pred", "Q_target", "radius", "predicted_max_u", "target_max_u"],
        flux_rows,
    )

    y_profile = coord[0, 1, :, throat_idx].detach().cpu().numpy()
    pred_profile = outputU[0, 0, :, throat_idx].detach().cpu().numpy()
    target_profile = target_u_full[0, :, throat_idx].detach().cpu().numpy()
    raw_cfd_profile = cs_cfd(y_profile)
    v_profile = outputV[0, 0, :, throat_idx].detach().cpu().numpy()
    p_profile = outputP[0, 0, :, throat_idx].detach().cpu().numpy()
    write_csv(
        output_dir / pred_cfg.get("throat_csv_name", "throat_profile.csv"),
        ["y", "u_pred", "u_target_flux_corrected", "u_raw_cfd_interpolated", "v_pred", "p_pred"],
        zip(y_profile.tolist(), pred_profile.tolist(), target_profile.tolist(), raw_cfd_profile.tolist(), v_profile.tolist(), p_profile.tolist()),
    )

    plots = pred_cfg.get("plots", {})
    save_contour(output_dir / plots.get("velocity_magnitude", "velocity_magnitude_contour.png"), x_np, y_np, vm_np, "Velocity magnitude with flux-corrected soft supervision", "Velocity magnitude (m/s)")
    save_contour(output_dir / plots.get("u_velocity", "u_velocity_contour.png"), x_np, y_np, u_np, "U velocity contour", "U velocity (m/s)")
    save_contour(output_dir / plots.get("v_velocity", "v_velocity_contour.png"), x_np, y_np, v_np, "V velocity contour", "V velocity (m/s)")
    save_contour(output_dir / plots.get("pressure", "pressure_contour.png"), x_np, y_np, p_np, "Pressure contour", "Pressure")

    plt.figure(figsize=(10, 4))
    plt.plot(x_mid_np, Q_pred_np, label="predicted Q(x)")
    plt.axhline(Q_target_value, linestyle="--", label="target Q")
    plt.xlabel("x (m)")
    plt.ylabel("2D flow rate Q(x)")
    plt.title("Flux conservation check")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / plots.get("flux", "flux_conservation_check.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(10, 4))
    plt.plot(x_mid_np, pred_max_u_np, label="predicted max U per section")
    plt.plot(x_mid_np, target_max_u_np, linestyle="--", label="target max U per section")
    plt.axvline(float(x_mid[throat_idx].detach().cpu()), linestyle=":", label="throat")
    plt.xlabel("x (m)")
    plt.ylabel("max U(y,x) (m/s)")
    plt.title("Acceleration near stenosis")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / plots.get("acceleration", "acceleration_near_stenosis.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(y_profile, pred_profile, label="trained prediction")
    plt.plot(y_profile, target_profile, label="flux-corrected target", linestyle="--")
    plt.plot(y_profile, raw_cfd_profile, label="raw CFD line data interp", linestyle=":")
    plt.xlabel("Y (m)")
    plt.ylabel("U (m/s)")
    plt.title(f"Throat profile check at x = {float(x_mid[throat_idx].detach().cpu()):.5f} m")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / plots.get("throat_profile", "throat_profile_check.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(10, 3))
    plt.plot(x_mid_np, R_np, label="local radius R(x)")
    plt.axvline(float(x_mid[throat_idx].detach().cpu()), linestyle="--", label="throat")
    plt.fill_between(
        x_mid_np,
        0,
        R_np,
        where=stenosis_mask.detach().cpu().numpy(),
        alpha=0.2,
        label="acceleration-loss region",
    )
    plt.xlabel("x (m)")
    plt.ylabel("R(x) (m)")
    plt.title("Stenosis region used for soft acceleration loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / plots.get("stenosis_geometry", "stenosis_geometry.png"), dpi=200)
    plt.close()

    summary = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint_loaded.get("epoch", -1)),
        "max_velocity_magnitude": float(Vmagnitude.max().detach().cpu()),
        "min_velocity_magnitude": float(Vmagnitude.min().detach().cpu()),
        "max_u": float(outputU[0, 0].max().detach().cpu()),
        "min_u": float(outputU[0, 0].min().detach().cpu()),
        "max_v": float(outputV[0, 0].max().detach().cpu()),
        "min_v": float(outputV[0, 0].min().detach().cpu()),
        "max_pressure": float(outputP[0, 0].max().detach().cpu()),
        "min_pressure": float(outputP[0, 0].min().detach().cpu()),
        "throat_column_index": throat_idx,
        "throat_x": float(x_mid[throat_idx].detach().cpu()),
        "throat_radius": float(R[0, throat_idx].detach().cpu()),
        "inlet_radius": float(R[0, 0].detach().cpu()),
        "predicted_throat_max_u": float(outputU[0, 0, :, throat_idx].max().detach().cpu()),
        "target_throat_max_u": float(target_u_full[0, :, throat_idx].max().detach().cpu()),
        "predicted_inlet_max_u": float(outputU[0, 0, :, 0].max().detach().cpu()),
        "target_inlet_max_u": float(target_u_full[0, :, 0].max().detach().cpu()),
        "target_flux": Q_target_value,
        "mean_absolute_flux_error": float(np.mean(np.abs(Q_pred_np - Q_target_value))),
        "relative_mean_absolute_flux_error": float(np.mean(np.abs(Q_pred_np - Q_target_value)) / max(abs(Q_target_value), 1.0e-12)),
    }
    with open(output_dir / pred_cfg.get("summary_json_name", "prediction_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Number of training epochs = {summary['checkpoint_epoch']}")
    print(f"max |V| = {summary['max_velocity_magnitude']}")
    print(f"max U = {summary['max_u']}")
    print(f"throat x = {summary['throat_x']}")
    print(f"predicted throat max U = {summary['predicted_throat_max_u']}")
    print(f"target throat max U = {summary['target_throat_max_u']}")
    print(f"predicted inlet max U = {summary['predicted_inlet_max_u']}")
    print(f"target inlet max U = {summary['target_inlet_max_u']}")
    print(f"Prediction outputs saved to {output_dir.resolve()}")
    return output_dir


parser = argparse.ArgumentParser(description="Run prediction and save diagnostics for the flux-corrected PhyGeoNet model.")
parser.add_argument("--config", default="configs.yaml", help="Path to configs.yaml")
args = parser.parse_args()
run_prediction(args.config)
