import pytest
import torch
from copy import deepcopy

from core.train import TrainerSteady

@pytest.fixture()
def steady_trainer(config):
    cfg = deepcopy(config)
    cfg["test_for_bugs"] = False
    cfg["sampling"]["save_resampled_points_plot"] = False

    adam_itt = 100
    lbfgs_itt = 5
    adaptive = True
    resample_every = 10
    adaptive_start = 1000
    log_every = 1


    cfg["sampling"]["steady"]["num_interior"] = 16
    cfg["sampling"]["steady"]["num_inlet"] = 8
    cfg["sampling"]["steady"]["num_outlet"] = 8
    cfg["sampling"]["steady"]["num_walls"] = 8
    cfg["sampling"]["steady"]["num_initial"] = 8
    cfg["sampling"]["adaptive"] = adaptive
    cfg["sampling"]["resample_every"] = resample_every
    cfg["sampling"]["adaptive_start"] = adaptive_start
    cfg["training"]["adam_itt"] = adam_itt
    cfg["training"]["lbfgs_itt"] = lbfgs_itt
    cfg["training"]["log_every"] = log_every
    cfg["neural_network"]["num_layers"] = 1
    cfg["neural_network"]["neurons_per_layer"] = 16

    geom_params = {
        "severity": float(cfg["experiments"][cfg["experiment"]]["stenosis_severity"]),
        "x_center": float(cfg["experiments"][cfg["experiment"]]["stenosis_center"]),
        "width": float(cfg["experiments"][cfg["experiment"]]["width"]),
    }
    return TrainerSteady(geom_params=geom_params, config=cfg)

def test_attributes(config, steady_trainer):

    tensor_attrs = (
        "lb", "ub",
        "x_f", "y_f",
        "x_in", "y_in",
        "x_out", "y_out",
        "x_wall", "y_wall",
    )
    
    expected_dtype = torch.float64 if config.get("ftype") == "torch.float64" else torch.float32

    expected_shapes = {
        "lb": (3,),
        "ub": (3,),
        "x_f": (16, 1),
        "y_f": (16, 1),
        "x_in": (8, 1),
        "y_in": (8, 1),
        "x_out": (8, 1),
        "y_out": (8, 1),
        "x_wall": (8, 1),
        "y_wall": (8, 1),
    }

    for name in tensor_attrs:
        tensor = getattr(steady_trainer, name)
        assert isinstance(tensor, torch.Tensor), f"{name} must be a tensor"
        assert tensor.dtype == expected_dtype, f"{name} has wrong dtype"
        # assert tensor.device == steady_trainer.device, f"{name} on wrong device"
        assert tensor.shape == expected_shapes[name], f"{name} has wrong shape"
        assert torch.isfinite(tensor).all(), f"{name} contains non-finite tensor values"

    assert isinstance(steady_trainer.resample_every, int)
    assert isinstance(steady_trainer.adaptive, bool)
    assert isinstance(steady_trainer.adaptive_start, int)
    assert isinstance(steady_trainer.w_phys, float)
    assert isinstance(steady_trainer.w_bc, float)
    assert callable(steady_trainer.radius_fn)
    assert callable(steady_trainer.normal_top_fn)
    assert callable(steady_trainer.normal_bot_fn)

def test_loss_fn(steady_trainer):

    total_loss, logs = steady_trainer.loss_fn(return_pointwise=False, eval=False)
    assert isinstance(total_loss, torch.Tensor)
    assert isinstance(logs, dict)
    for key, val in logs.items():
        assert isinstance(val, (torch.Tensor, float)), f"{key} has unsupported type"

    total_loss, logs, points, r_point = steady_trainer.loss_fn(return_pointwise=True, eval=False)
    assert total_loss.shape == torch.Size([])
    assert isinstance(logs, dict)
    assert points.shape == (16,2)
    assert r_point.shape == (16, )

def test_training(steady_trainer):

    initial_loss, _ = steady_trainer.loss_fn(return_pointwise=False, eval=False)
    steady_trainer.train()
    final_loss, _ = steady_trainer.loss_fn(return_pointwise=False, eval=False)

    assert final_loss < initial_loss, "Training did not reduce the loss"