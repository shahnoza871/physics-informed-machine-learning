from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def _as_1d_float(arr: np.ndarray, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64).reshape(-1)
    if out.size == 0:
        raise ValueError(f"'{name}' is empty")
    if not np.isfinite(out).all():
        raise ValueError(f"'{name}' contains non-finite values")
    return out


def _extract_uvp(
    benchmark_data: dict[str, np.ndarray],
    prediction_data: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    u_true = _as_1d_float(benchmark_data["u"], "benchmark_data['u']")
    v_true = _as_1d_float(benchmark_data["v"], "benchmark_data['v']")
    p_true = _as_1d_float(benchmark_data["p"], "benchmark_data['p']")

    u_pred = _as_1d_float(prediction_data["u"], "prediction_data['u']")
    v_pred = _as_1d_float(prediction_data["v"], "prediction_data['v']")
    p_pred = _as_1d_float(prediction_data["p"], "prediction_data['p']")

    expected = u_true.shape
    if not (
        v_true.shape == p_true.shape == u_pred.shape == v_pred.shape == p_pred.shape == expected
    ):
        raise ValueError(
            "All benchmark/prediction fields must have the same flattened shape; "
            f"got u_true={u_true.shape}, v_true={v_true.shape}, p_true={p_true.shape}, "
            f"u_pred={u_pred.shape}, v_pred={v_pred.shape}, p_pred={p_pred.shape}"
        )
    return u_true, v_true, p_true, u_pred, v_pred, p_pred


def _safe_relative_error(pred: np.ndarray, true: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return np.abs(pred - true) / np.maximum(np.abs(true), eps)


def _safe_r2(true: np.ndarray, pred: np.ndarray, eps: float = 1e-12) -> float:
    denom = float(np.sum((true - np.mean(true)) ** 2))
    if denom <= eps:
        return float("nan")
    return float(1.0 - np.sum((pred - true) ** 2) / denom)


def _aggregate_by_axis(
    values: np.ndarray,
    axis_flat: np.ndarray,
    axis_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    axis_vals = _as_1d_float(axis_flat, axis_name)
    if axis_vals.shape != values.shape:
        raise ValueError(f"'{axis_name}' must have shape {values.shape}, got {axis_vals.shape}")
    uniq_axis = np.unique(axis_vals)
    agg = np.empty_like(uniq_axis)
    for i, axis_val in enumerate(uniq_axis):
        mask = np.isclose(axis_vals, axis_val, rtol=1e-9, atol=1e-12)
        agg[i] = np.mean(values[mask])
    return uniq_axis, agg


def _aggregate_by_time(values: np.ndarray, t_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _aggregate_by_axis(values, t_flat, "benchmark_data['t']")


# ------------------------------------ basic eval functions ----------------------------------------------

def pinn_benchmark_residuals(
    benchmark_data: dict[str, np.ndarray],
    prediction_data: dict[str, np.ndarray],
    device: torch.device | None = None,
) -> dict[str, np.ndarray]:
    """
    Residuals for each variable:
      residual = prediction - benchmark.
    """
    del device  # kept for backward compatibility with existing calls

    u_true, v_true, p_true, u_pred, v_pred, p_pred = _extract_uvp(benchmark_data, prediction_data)
    return {
        "u_res": u_pred - u_true,
        "v_res": v_pred - v_true,
        "p_res": p_pred - p_true,
    }


def pinn_benchmark_relative_errors(
    benchmark_data: dict[str, np.ndarray],
    prediction_data: dict[str, np.ndarray],
    eps: float = 1e-12,
) -> dict[str, np.ndarray]:
    """
    Pointwise relative errors for each variable:
      abs(pred - true) / max(abs(true), eps)
    """
    u_true, v_true, p_true, u_pred, v_pred, p_pred = _extract_uvp(benchmark_data, prediction_data)
    return {
        "u_err": _safe_relative_error(u_pred, u_true, eps=eps),
        "v_err": _safe_relative_error(v_pred, v_true, eps=eps),
        "p_err": _safe_relative_error(p_pred, p_true, eps=eps),
    }


def pinn_benchmark_metrics(
    benchmark_data: dict[str, np.ndarray],
    prediction_data: dict[str, np.ndarray],
    eps: float = 1e-12,
) -> dict[str, float]:
    """
    Scalar metrics per field: MSE, RMSE, MAE, max-abs, relative-L2, mean relative error, R2.
    """
    u_true, v_true, p_true, u_pred, v_pred, p_pred = _extract_uvp(benchmark_data, prediction_data)
    residuals = pinn_benchmark_residuals(benchmark_data, prediction_data)
    rel_errors = pinn_benchmark_relative_errors(benchmark_data, prediction_data, eps=eps)

    metrics: dict[str, float] = {}
    for field, true_arr, pred_arr in (
        ("u", u_true, u_pred),
        ("v", v_true, v_pred),
        ("p", p_true, p_pred),
    ):
        res = residuals[f"{field}_res"]
        rel = rel_errors[f"{field}_err"]
        mse = float(np.mean(res**2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(res)))
        max_abs = float(np.max(np.abs(res)))
        rel_l2 = float(np.linalg.norm(res) / (np.linalg.norm(true_arr) + eps))
        mean_rel = float(np.mean(rel))
        metrics[f"{field}_mse"] = mse
        metrics[f"{field}_rmse"] = rmse
        metrics[f"{field}_mae"] = mae
        metrics[f"{field}_max_abs_err"] = max_abs
        metrics[f"{field}_rel_l2"] = rel_l2
        metrics[f"{field}_mean_rel_err"] = mean_rel
        metrics[f"{field}_r2"] = _safe_r2(true_arr, pred_arr, eps=eps)

    metrics["num_points"] = float(u_true.size)
    return metrics


# ------------------------------------ visualization / saving ----------------------------------------------

def _plot_residual_histograms(
    residuals: dict[str, np.ndarray],
    out_path: Path,
    prefix: str,
    hist_bins: int,
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, key, title, color in (
        (axes[0], "u_res", "u residual", "tab:blue"),
        (axes[1], "v_res", "v residual", "tab:green"),
        (axes[2], "p_res", "p residual", "tab:red"),
    ):
        vals = np.asarray(residuals[key]).reshape(-1)
        ax.hist(vals, bins=hist_bins, color=color, alpha=0.85)
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_title(title)
        ax.set_xlabel("value")
        ax.set_ylabel("count")
    fig.tight_layout()
    residual_hist_path = out_path / f"{prefix}_residual_hist.png"
    fig.savefig(residual_hist_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    return residual_hist_path


def _plot_relative_error_histograms(
    rel_errors: dict[str, np.ndarray],
    out_path: Path,
    prefix: str,
    hist_bins: int,
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, key, title, color in (
        (axes[0], "u_err", "u relative error", "tab:blue"),
        (axes[1], "v_err", "v relative error", "tab:green"),
        (axes[2], "p_err", "p relative error", "tab:red"),
    ):
        vals = np.asarray(rel_errors[key]).reshape(-1)
        vals = vals[np.isfinite(vals)]
        ax.hist(vals, bins=hist_bins, color=color, alpha=0.85)
        ax.set_title(title)
        ax.set_xlabel("value")
        ax.set_ylabel("count")
    fig.tight_layout()
    rel_hist_path = out_path / f"{prefix}_relative_error_hist.png"
    fig.savefig(rel_hist_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    return rel_hist_path


def _plot_mean_absolute_residual_vs_time(
    benchmark_data: dict[str, np.ndarray],
    residuals: dict[str, np.ndarray],
    out_path: Path,
    prefix: str,
) -> Path:
    t_vals = _as_1d_float(benchmark_data["t"], "benchmark_data['t']")
    t_axis, u_res_t = _aggregate_by_time(np.abs(residuals["u_res"]), t_vals)
    _, v_res_t = _aggregate_by_time(np.abs(residuals["v_res"]), t_vals)
    _, p_res_t = _aggregate_by_time(np.abs(residuals["p_res"]), t_vals)

    fig, ax = plt.subplots(1, 1, figsize=(7.5, 4.2))
    ax.plot(t_axis, u_res_t, label="u", linewidth=2)
    ax.plot(t_axis, v_res_t, label="v", linewidth=2)
    ax.plot(t_axis, p_res_t, label="p", linewidth=2)
    ax.set_title("Mean absolute residual vs time")
    ax.set_xlabel("time")
    ax.set_ylabel("mean absolute residual")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    res_time_path = out_path / f"{prefix}_residual_vs_time.png"
    fig.savefig(res_time_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    return res_time_path


def _plot_mean_relative_error_vs_time(
    benchmark_data: dict[str, np.ndarray],
    rel_errors: dict[str, np.ndarray],
    out_path: Path,
    prefix: str,
) -> Path:
    t_vals = _as_1d_float(benchmark_data["t"], "benchmark_data['t']")
    t_axis, u_err_t = _aggregate_by_time(rel_errors["u_err"], t_vals)
    _, v_err_t = _aggregate_by_time(rel_errors["v_err"], t_vals)
    _, p_err_t = _aggregate_by_time(rel_errors["p_err"], t_vals)

    fig, ax = plt.subplots(1, 1, figsize=(7.5, 4.2))
    ax.plot(t_axis, u_err_t, label="u", linewidth=2)
    ax.plot(t_axis, v_err_t, label="v", linewidth=2)
    ax.plot(t_axis, p_err_t, label="p", linewidth=2)
    ax.set_title("Mean relative error vs time")
    ax.set_xlabel("time")
    ax.set_ylabel("mean relative error")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    err_time_path = out_path / f"{prefix}_relative_error_vs_time.png"
    fig.savefig(err_time_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    return err_time_path


def _plot_residuals_relative_errors_vs_axis(
    benchmark_data: dict[str, np.ndarray],
    residuals: dict[str, np.ndarray],
    rel_errors: dict[str, np.ndarray],
    axis_key: str,
    out_path: Path,
    prefix: str,
) -> Path:
    if axis_key not in benchmark_data:
        raise KeyError(
            f"benchmark_data['{axis_key}'] is required for residual/relative-error vs {axis_key} plot"
        )

    axis_values = _as_1d_float(benchmark_data[axis_key], f"benchmark_data['{axis_key}']")
    axis_label = axis_key

    axis, u_res_axis = _aggregate_by_axis(
        np.abs(residuals["u_res"]),
        axis_values,
        f"benchmark_data['{axis_key}']",
    )
    _, v_res_axis = _aggregate_by_axis(
        np.abs(residuals["v_res"]),
        axis_values,
        f"benchmark_data['{axis_key}']",
    )
    _, p_res_axis = _aggregate_by_axis(
        np.abs(residuals["p_res"]),
        axis_values,
        f"benchmark_data['{axis_key}']",
    )

    axis, u_err_axis = _aggregate_by_axis(
        rel_errors["u_err"],
        axis_values,
        f"benchmark_data['{axis_key}']",
    )
    _, v_err_axis = _aggregate_by_axis(
        rel_errors["v_err"],
        axis_values,
        f"benchmark_data['{axis_key}']",
    )
    _, p_err_axis = _aggregate_by_axis(
        rel_errors["p_err"],
        axis_values,
        f"benchmark_data['{axis_key}']",
    )

    fig, axes = plt.subplots(2, 1, figsize=(8.5, 7.2), sharex=True)

    axes[0].plot(axis, u_res_axis, label="u", linewidth=2)
    axes[0].plot(axis, v_res_axis, label="v", linewidth=2)
    axes[0].plot(axis, p_res_axis, label="p", linewidth=2)
    axes[0].set_title(f"Mean absolute residual vs {axis_label}")
    axes[0].set_ylabel("mean absolute residual")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(axis, u_err_axis, label="u", linewidth=2)
    axes[1].plot(axis, v_err_axis, label="v", linewidth=2)
    axes[1].plot(axis, p_err_axis, label="p", linewidth=2)
    axes[1].set_title(f"Mean relative error vs {axis_label}")
    axes[1].set_xlabel(axis_label)
    axes[1].set_ylabel("mean relative error")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    axis_plot_path = out_path / f"{prefix}_residual_relative_error_vs_{axis_key}.png"
    fig.savefig(axis_plot_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    return axis_plot_path


def pinn_plot_residuals_relative_errors_vs_x(
    benchmark_data: dict[str, np.ndarray],
    residuals: dict[str, np.ndarray],
    rel_errors: dict[str, np.ndarray],
    out_dir: str | Path = "./diagnosis",
    prefix: str = "benchmark",
) -> str:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    return str(
        _plot_residuals_relative_errors_vs_axis(
            benchmark_data=benchmark_data,
            residuals=residuals,
            rel_errors=rel_errors,
            axis_key="x",
            out_path=out_path,
            prefix=prefix,
        )
    )


def pinn_plot_residuals_relative_errors_vs_y(
    benchmark_data: dict[str, np.ndarray],
    residuals: dict[str, np.ndarray],
    rel_errors: dict[str, np.ndarray],
    out_dir: str | Path = "./diagnosis",
    prefix: str = "benchmark",
) -> str:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    return str(
        _plot_residuals_relative_errors_vs_axis(
            benchmark_data=benchmark_data,
            residuals=residuals,
            rel_errors=rel_errors,
            axis_key="y",
            out_path=out_path,
            prefix=prefix,
        )
    )


def _save_metrics_files(metrics: dict[str, float], out_path: Path, prefix: str) -> tuple[Path, Path]:
    metrics_csv_path = out_path / f"{prefix}_metrics.csv"
    with metrics_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key in sorted(metrics):
            writer.writerow([key, metrics[key]])

    metrics_json_path = out_path / f"{prefix}_metrics.json"
    with metrics_json_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics_csv_path, metrics_json_path


def _save_raw_residuals_relative_errors(
    benchmark_data: dict[str, np.ndarray],
    residuals: dict[str, np.ndarray],
    rel_errors: dict[str, np.ndarray],
    out_path: Path,
    prefix: str,
) -> Path:
    t_vals = _as_1d_float(benchmark_data["t"], "benchmark_data['t']")
    raw_npz_path = out_path / f"{prefix}_residuals_relative_errors.npz"
    np.savez(
        raw_npz_path,
        t=t_vals,
        **residuals,
        **rel_errors,
    )
    return raw_npz_path


def run_benchmark_diagnosis(
    benchmark_data: dict[str, np.ndarray],
    prediction_data: dict[str, np.ndarray],
    out_dir: str | Path = "./diagnosis",
    prefix: str = "benchmark",
    eps: float = 1e-12,
    hist_bins: int = 80,
) -> dict[str, object]:
    """
    End-to-end diagnosis:
      1) compute residuals + relative errors
      2) plot and save figures
      3) compute and save scalar metrics

    Returns:
      {
        "metrics": {...},
        "files": {
            "residual_hist",
            "relative_error_hist",
            "residual_vs_time",
            "relative_error_vs_time",
            "residual_relative_error_vs_x",
            "residual_relative_error_vs_y",
            "metrics_csv",
            "metrics_json",
            "raw_npz",
        }
      }
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    residuals = pinn_benchmark_residuals(benchmark_data, prediction_data)
    rel_errors = pinn_benchmark_relative_errors(benchmark_data, prediction_data, eps=eps)
    metrics = pinn_benchmark_metrics(benchmark_data, prediction_data, eps=eps)

    residual_hist_path = _plot_residual_histograms(residuals, out_path, prefix, hist_bins)
    rel_hist_path = _plot_relative_error_histograms(rel_errors, out_path, prefix, hist_bins)
    res_time_path = _plot_mean_absolute_residual_vs_time(benchmark_data, residuals, out_path, prefix)
    err_time_path = _plot_mean_relative_error_vs_time(benchmark_data, rel_errors, out_path, prefix)
    res_err_vs_x_path = pinn_plot_residuals_relative_errors_vs_x(
        benchmark_data=benchmark_data,
        residuals=residuals,
        rel_errors=rel_errors,
        out_dir=out_path,
        prefix=prefix,
    )
    res_err_vs_y_path = pinn_plot_residuals_relative_errors_vs_y(
        benchmark_data=benchmark_data,
        residuals=residuals,
        rel_errors=rel_errors,
        out_dir=out_path,
        prefix=prefix,
    )
    metrics_csv_path, metrics_json_path = _save_metrics_files(metrics, out_path, prefix)
    raw_npz_path = _save_raw_residuals_relative_errors(
        benchmark_data=benchmark_data,
        residuals=residuals,
        rel_errors=rel_errors,
        out_path=out_path,
        prefix=prefix,
    )

    return {
        "metrics": metrics,
        "files": {
            "residual_hist": str(residual_hist_path),
            "relative_error_hist": str(rel_hist_path),
            "residual_vs_time": str(res_time_path),
            "relative_error_vs_time": str(err_time_path),
            "residual_relative_error_vs_x": str(res_err_vs_x_path),
            "residual_relative_error_vs_y": str(res_err_vs_y_path),
            "metrics_csv": str(metrics_csv_path),
            "metrics_json": str(metrics_json_path),
            "raw_npz": str(raw_npz_path),
        },
    }


# ------------------------------------ physics-based eval functions ----------------------------------------------

def pinn_benchmark_conservation_metrics():
    """
    mass conservation, momentum conservation, energy conservation, etc.
    """
    pass
