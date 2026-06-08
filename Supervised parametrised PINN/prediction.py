from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import torch
import yaml

from models import ParamStenosisPINN
from training import (
    load_config,
    plot_contours,
    predict_dataframe,
    prediction_summary,
    save_flux_profile,
    save_prediction_npz,
)


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> Dict[str, Any]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Run training.py first or pass --checkpoint."
        )
    # weights_only=False is intentional because the checkpoint stores config and scalers dictionaries.
    return torch.load(checkpoint_path, map_location=device, weights_only=False)


def run_prediction(config_path: str | Path, checkpoint: str | Path | None = None, device_arg: str | None = None) -> Path:
    cfg = load_config(config_path)
    out_dir = Path(cfg["data"]["output_dir"])
    if not out_dir.is_absolute():
        out_dir = Path(__file__).resolve().parent / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = Path(checkpoint) if checkpoint else out_dir / "param_pinn_checkpoint.pt"
    if not checkpoint_path.is_absolute():
        checkpoint_path = Path(__file__).resolve().parent / checkpoint_path

    device = torch.device(device_arg if device_arg else ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = load_checkpoint(checkpoint_path, device)

    saved_cfg = ckpt.get("config", cfg)
    # Use the current config for prediction resolution/output directory, but preserve the trained model shape.
    model_cfg = saved_cfg.get("model", cfg["model"])
    scalers = ckpt["scalers"]

    model = ParamStenosisPINN(
        hidden=int(model_cfg["hidden"]),
        depth=int(model_cfg["depth"]),
        activation=str(model_cfg["activation"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    pred = predict_dataframe(model, cfg, scalers, device)
    s = cfg["data"]["predict_severity"]
    pred_path = out_dir / f"predicted_s{s}_grid.csv"
    pred.to_csv(pred_path, index=False)
    save_prediction_npz(pred, cfg, out_dir)

    metrics = ckpt.get("metrics", {})
    with open(out_dir / "prediction_summary.json", "w", encoding="utf-8") as f:
        json.dump(prediction_summary(pred, metrics, cfg, scalers), f, indent=2)

    with open(out_dir / "prediction_config_used.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    if bool(cfg["prediction"].get("make_plots", True)):
        plot_contours(pred, cfg, out_dir)
        save_flux_profile(pred, cfg, out_dir)

    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"Saved prediction grid to: {pred_path}")
    print(f"Saved prediction plots/arrays to: {out_dir.resolve()}")
    return pred_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict fields from a trained parametrized PINN checkpoint.")
    parser.add_argument("--config", default="configs.yaml", help="Path to YAML configuration file.")
    parser.add_argument("--checkpoint", default=None, help="Optional checkpoint path. Default: predictions/param_pinn_checkpoint.pt")
    parser.add_argument("--device", default=None, help="Optional device override, e.g. cpu or cuda.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_prediction(args.config, checkpoint=args.checkpoint, device_arg=args.device)


if __name__ == "__main__":
    main()
