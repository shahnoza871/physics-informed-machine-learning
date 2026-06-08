import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from core.prediction import (
    load_all_predictions,
    load_prediction_dict,
    read_benchmark,
    snapshot_unstructured_mesh,
    to_space_time_from_flat,
)
from core.train import Trainer


EXP = "experiment_2"
FILENAME = "tube_wout_s_par"

DEFAULT_TIME = 0.5
TIME_MIN = 0.5
TIME_MAX = 10.0
TIME_INCREMENT = 0.5

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = (PROJECT_ROOT / ".." / ".." / EXP).resolve()
TRAINER_PATH = PROJECT_ROOT / EXP / "pinn.pth"


def _time_suffix(time_value: float) -> str:
    return f"{int(time_value)}" if float(time_value).is_integer() else str(time_value)


def _selected_time() -> float:
    raw = os.getenv("PINN_BENCHMARK_TIME", str(DEFAULT_TIME))
    try:
        time_value = float(raw)
    except ValueError as exc:
        raise ValueError(f"PINN_BENCHMARK_TIME must be a float, got '{raw}'") from exc

    in_bounds = TIME_MIN <= time_value <= TIME_MAX
    on_grid = np.isclose(time_value / TIME_INCREMENT, round(time_value / TIME_INCREMENT))
    if not (in_bounds and on_grid):
        raise ValueError(
            f"PINN_BENCHMARK_TIME must be in [{TIME_MIN}, {TIME_MAX}] with step {TIME_INCREMENT}, got {time_value}"
        )
    return time_value


@pytest.fixture(scope="module")
def benchmark_time() -> float:
    try:
        return _selected_time()
    except ValueError as exc:
        pytest.fail(str(exc))


@pytest.fixture(scope="module")
def benchmark_csv_path(benchmark_time: float) -> Path:
    return BENCHMARK_DIR / f"{FILENAME}_{_time_suffix(benchmark_time)}_s.csv"


@pytest.fixture(scope="module")
def raw_snapshot_df(benchmark_csv_path: Path) -> pd.DataFrame:
    assert benchmark_csv_path.exists(), f"Missing benchmark snapshot: {benchmark_csv_path}"
    return pd.read_csv(benchmark_csv_path)


@pytest.fixture(scope="module")
def benchmark_data(benchmark_time: float) -> dict[str, np.ndarray]:
    # dt=t produces a single-time read, which keeps this test light.
    return read_benchmark(
        exp=EXP,
        filename=FILENAME,
        tTerminal=benchmark_time,
        dt=benchmark_time,
    )


@pytest.fixture(scope="module")
def checkpoint_data():
    if not TRAINER_PATH.exists():
        pytest.skip(f"Missing model checkpoint required for this test module: {TRAINER_PATH}")
    return torch.load(str(TRAINER_PATH), map_location=torch.device("cpu"))


@pytest.fixture(scope="module")
def checkpoint_trainer(checkpoint_data):
    geom_params = checkpoint_data["geom_params"]
    trainer = Trainer(geom_params=geom_params)
    trainer.model.load_state_dict(checkpoint_data["state_dict"])
    trainer.model.to(torch.device("cpu"))
    trainer.model.eval()
    return trainer

@pytest.fixture()
def benchmark_dict(checkpoint_data, benchmark_time):
    exp = checkpoint_data.get("experiment", EXP)
    return read_benchmark(
        exp=exp,
        filename=FILENAME,
        tTerminal=benchmark_time,
        dt=benchmark_time,
    )

@pytest.fixture()
def pred_dict(checkpoint_trainer, checkpoint_data, benchmark_dict):
    exp = checkpoint_data.get("experiment", EXP)

    return load_all_predictions(
        trainer=checkpoint_trainer,
        device=torch.device("cpu"),
        benchmark_data=benchmark_dict,
    )

def test_snapshot_file_exists(benchmark_csv_path: Path):
    assert benchmark_csv_path.exists(), f"Expected benchmark file not found: {benchmark_csv_path}"


def test_raw_snapshot_schema_and_values(raw_snapshot_df: pd.DataFrame, benchmark_time: float):
    required = {"time_step", "x", "y", "u_v", "v_v", "pressure"}
    assert required.issubset(raw_snapshot_df.columns), f"Missing required columns from raw CSV: {required}"

    numeric = raw_snapshot_df[list(required)].to_numpy(dtype=np.float64)
    assert np.isfinite(numeric).all(), "Raw snapshot contains non-finite values"
    assert np.allclose(raw_snapshot_df["time_step"].to_numpy(dtype=np.float64), benchmark_time)


def test_shapes_types(
    pred_dict: pd.DataFrame,
    benchmark_dict: dict[str, np.ndarray],
):

    x_pred = pred_dict["x"]
    y_pred = pred_dict["y"]
    t_pred = pred_dict["t"]
    u_pred = pred_dict["u"]
    v_pred = pred_dict["v"]
    p_pred = pred_dict["p"]

    x_true = benchmark_dict["x"]
    y_true = benchmark_dict["y"]
    t_true = benchmark_dict["t"]
    u_true = benchmark_dict["u"]
    v_true = benchmark_dict["v"]
    p_true = benchmark_dict["p"]

    assert type(x_pred) == np.ndarray, "x is not of np.ndarray type"
    assert type(x_pred) == type(x_true) == type(y_pred) == type(y_true) == type(t_pred) == type(t_true) == type(u_pred), "not all types are np.ndarray"
    assert type(u_pred) == type(u_true) == type(v_pred) == type(v_true) == type(p_pred) == type(p_true) == np.ndarray, "not all types are np.ndarray"

    assert x_pred.ndim == 1, "x is not flat"
    assert x_pred.shape == y_pred.shape == t_pred.shape == u_pred.shape == v_pred.shape == p_pred.shape, "not all shapes are the same"
    assert x_pred.shape == x_true.shape == y_true.shape == t_true.shape == u_true.shape == v_true.shape == p_true.shape, "not all shapes are the same"

    assert np.isclose(x_pred, x_true).all(), "x values of prediction data and benchmark data are not close"
    assert np.isclose(y_pred, y_true).all(), "y values of prediction data and benchmark data are not close"
    assert np.isclose(t_pred, t_true).all(), "t values of prediction data and benchmark data are not close"


def test_read_benchmark_single_time_matches_raw(
    raw_snapshot_df: pd.DataFrame,
    benchmark_data: dict[str, np.ndarray],
    benchmark_time: float,
):
    assert set(benchmark_data) == {"x", "y", "u", "v", "p", "t"}
    assert all(isinstance(benchmark_data[key], np.ndarray) for key in benchmark_data)
    assert len(benchmark_data["x"]) == len(raw_snapshot_df)

    np.testing.assert_allclose(benchmark_data["x"], raw_snapshot_df["x"].to_numpy())
    np.testing.assert_allclose(benchmark_data["y"], raw_snapshot_df["y"].to_numpy())
    np.testing.assert_allclose(benchmark_data["u"], raw_snapshot_df["u_v"].to_numpy())
    np.testing.assert_allclose(benchmark_data["v"], raw_snapshot_df["v_v"].to_numpy())
    np.testing.assert_allclose(benchmark_data["p"], raw_snapshot_df["pressure"].to_numpy())
    np.testing.assert_allclose(benchmark_data["t"], benchmark_time)


def test_to_space_time_from_real_snapshot(
    benchmark_data: dict[str, np.ndarray],
    raw_snapshot_df: pd.DataFrame,
    benchmark_time: float,
):
    x_space, y_space, t_vals, u_space_time = to_space_time_from_flat(
        x_flat=benchmark_data["x"],
        y_flat=benchmark_data["y"],
        t_flat=benchmark_data["t"],
        field_flat=benchmark_data["u"],
    )

    assert x_space.shape == y_space.shape == (len(raw_snapshot_df),)
    assert t_vals.shape == (1,)
    assert u_space_time.shape == (len(raw_snapshot_df), 1)
    assert np.isclose(t_vals[0], benchmark_time)
    assert np.isfinite(u_space_time).all()

    np.testing.assert_allclose(
        np.sort(u_space_time[:, 0]),
        np.sort(raw_snapshot_df["u_v"].to_numpy()),
    )

def test_prediction_benchmark_inputs(checkpoint_data, checkpoint_trainer):
    # Check if x, y, t, data that comes out of read_benchmark is equal to
    # data that comes from load_all_predictions when benchmark_predict=True
    exp = checkpoint_data.get("experiment", EXP)
    benchmark = read_benchmark(
        exp=exp,
        filename=FILENAME,
        tTerminal=5.0,
        dt=TIME_INCREMENT,
    )

    predictions = load_all_predictions(
        trainer=checkpoint_trainer,
        device=torch.device("cpu"),
        benchmark_data=benchmark,
    )

    assert set(predictions) == {"x", "y", "t", "u", "v", "p"}

    np.testing.assert_allclose(np.asarray(predictions["x"]).reshape(-1), benchmark["x"])
    np.testing.assert_allclose(np.asarray(predictions["y"]).reshape(-1), benchmark["y"])
    np.testing.assert_allclose(np.asarray(predictions["t"]).reshape(-1), benchmark["t"])

    for key in ("u", "v", "p"):
        pred_field = np.asarray(predictions[key]).reshape(-1)
        bench_field = np.asarray(benchmark[key]).reshape(-1)
        assert pred_field.shape == bench_field.shape
        assert np.isfinite(pred_field).all()

def test_prediction_benchmark_snapshot(checkpoint_data, checkpoint_trainer):
    # Check if the snapshots coming from snapshot_unstructured_mesh for predicions (aka load_prediction_dict) 
    # are the same as the snapshots coming for benchmark (aka read_benchmark > snapshot_unstructured_mesh)
    exp = checkpoint_data.get("experiment", EXP)
    benchmark = read_benchmark(
        exp=exp,
        filename=FILENAME,
        tTerminal=5.0,
        dt=TIME_INCREMENT,
    )

    prediction_snapshots = load_prediction_dict(
        trainer=checkpoint_trainer,
        device=torch.device("cpu"),
        benchmark_data=benchmark,
    )

    benchmark_snapshots = snapshot_unstructured_mesh(
        x=benchmark["x"],
        y=benchmark["y"],
        t=benchmark["t"],
        u=benchmark["u"],
        v=benchmark["v"],
        p=benchmark["p"],
    )

    for key in ("x", "y"):
        np.testing.assert_allclose(
            np.asarray(prediction_snapshots[key]).reshape(-1),
            np.asarray(benchmark_snapshots[key]).reshape(-1),
        )

    for key in ("t_init", "t_mid", "t_last"):
        assert np.isclose(float(prediction_snapshots[key]), float(benchmark_snapshots[key]))

    for key in ("U_init", "V_init", "P_init", "U_mid", "V_mid", "P_mid", "U_last", "V_last", "P_last"):
        pred_field = np.asarray(prediction_snapshots[key]).reshape(-1)
        bench_field = np.asarray(benchmark_snapshots[key]).reshape(-1)
        assert pred_field.shape == bench_field.shape
        assert np.isfinite(pred_field).all()
