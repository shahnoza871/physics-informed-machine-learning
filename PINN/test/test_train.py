import torch
import math
from copy import deepcopy

import core.train as train_module
from core.train import Trainer
from core.helpers import set_seed


def _make_tiny_trainer(
    config,
    *,
    adam_itt,
    lbfgs_itt,
    adaptive,
    resample_every,
    adaptive_start,
    log_every,
):
    cfg = deepcopy(config)
    cfg["test_for_bugs"] = False
    cfg["sampling"]["save_resampled_points_plot"] = False
    cfg["sampling"]["num_interior"] = 16
    cfg["sampling"]["num_inlet"] = 8
    cfg["sampling"]["num_outlet"] = 8
    cfg["sampling"]["num_walls"] = 8
    cfg["sampling"]["num_initial"] = 8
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
    return Trainer(geom_params=geom_params, config=cfg)


def _disable_eval_plotting(monkeypatch):
    def _noop(*args, **kwargs):
        return None

    monkeypatch.setattr(train_module, "plot_interior_residuals", _noop)
    monkeypatch.setattr(train_module, "plot_inlet_residuals", _noop)
    monkeypatch.setattr(train_module, "plot_outlet_residuals", _noop)
    monkeypatch.setattr(train_module, "plot_ic_residuals", _noop)
    monkeypatch.setattr(train_module, "plot_wall_residuals", _noop)

def test_types(config, trainer):

    expected_dtype = torch.float64 if config.get("ftype") == "torch.float64" else torch.float32

    tensor_attrs = (
        "lb", "ub",
        "x_f", "y_f", "t_f",
        "x_ic", "y_ic", "t_ic",
        "x_in", "y_in", "t_in",
        "x_out", "y_out", "t_out",
        "x_wall", "y_wall", "t_wall",
    )
    for name in tensor_attrs:
        tensor = getattr(trainer, name)
        assert isinstance(tensor, torch.Tensor), f"{name} must be a tensor"
        assert tensor.dtype == expected_dtype, f"{name} has wrong dtype"
        assert tensor.device == trainer.device, f"{name} on wrong device"

    assert isinstance(trainer.device, torch.device)
    assert isinstance(trainer.dtype, torch.dtype)
    assert isinstance(trainer.n_f, int)
    assert isinstance(trainer.n_bc_inlet, int)
    assert isinstance(trainer.n_bc_outlet, int)
    assert isinstance(trainer.n_bc_wall, int)
    assert isinstance(trainer.n_ic, int)
    assert isinstance(trainer.resample_every, int)
    assert isinstance(trainer.adaptive, bool)
    assert isinstance(trainer.adaptive_start, int)
    assert isinstance(trainer.w_phys, float)
    assert isinstance(trainer.w_bc, float)
    assert isinstance(trainer.w_ic, float)
    assert callable(trainer.radius_fn)
    assert callable(trainer.normal_top_fn)
    assert callable(trainer.normal_bot_fn)

    total_loss, logs = trainer.loss_fn(return_pointwise=False, eval=False)
    assert isinstance(total_loss, torch.Tensor)
    assert isinstance(logs, dict)
    for key, val in logs.items():
        assert isinstance(val, (torch.Tensor, float)), f"{key} has unsupported type"

def test_all_finite(trainer):

    tensor_attrs = (
        "lb", "ub",
        "x_f", "y_f", "t_f",
        "x_ic", "y_ic", "t_ic",
        "x_in", "y_in", "t_in",
        "x_out", "y_out", "t_out",
        "x_wall", "y_wall", "t_wall",
    )
    for name in tensor_attrs:
        tensor = getattr(trainer, name)
        assert torch.isfinite(tensor).all(), f"{name} contains non-finite values"

    for name, param in trainer.model.named_parameters():
        assert torch.isfinite(param).all(), f"Model parameter {name} has non-finite values"

    total_loss, logs = trainer.loss_fn(return_pointwise=False, eval=False)
    assert torch.isfinite(total_loss).all(), "total_loss contains non-finite values"
    for key, val in logs.items():
        if isinstance(val, torch.Tensor):
            assert torch.isfinite(val).all(), f"{key} contains non-finite tensor values"
        else:
            assert math.isfinite(float(val)), f"{key} contains non-finite float values"

def test_shapes(trainer):

    expected_shapes = {
        "lb": (3,),
        "ub": (3,),
        "x_f": (trainer.n_f, 1),
        "y_f": (trainer.n_f, 1),
        "t_f": (trainer.n_f, 1),
        "x_ic": (trainer.n_ic, 1),
        "y_ic": (trainer.n_ic, 1),
        "t_ic": (trainer.n_ic, 1),
        "x_in": (trainer.n_bc_inlet, 1),
        "y_in": (trainer.n_bc_inlet, 1),
        "t_in": (trainer.n_bc_inlet, 1),
        "x_out": (trainer.n_bc_outlet, 1),
        "y_out": (trainer.n_bc_outlet, 1),
        "t_out": (trainer.n_bc_outlet, 1),
        "x_wall": (trainer.n_bc_wall, 1),
        "y_wall": (trainer.n_bc_wall, 1),
        "t_wall": (trainer.n_bc_wall, 1),
    }
    for name, shape in expected_shapes.items():
        assert getattr(trainer, name).shape == shape, f"{name} has wrong shape"

    total_loss, logs, points, r_point = trainer.loss_fn(return_pointwise=True, eval=False)
    assert total_loss.shape == torch.Size([])
    assert isinstance(logs, dict)
    assert points.shape == (trainer.n_f, 3)
    assert r_point.shape == (trainer.n_f,)

def test_loss_fn_return_contract(trainer):
    out_no_pointwise = trainer.loss_fn(return_pointwise=False, eval=False)
    assert isinstance(out_no_pointwise, tuple)
    assert len(out_no_pointwise) == 2
    total_loss, logs = out_no_pointwise
    assert isinstance(total_loss, torch.Tensor)
    assert total_loss.shape == torch.Size([])
    assert isinstance(logs, dict)

    out_pointwise = trainer.loss_fn(return_pointwise=True, eval=False)
    assert isinstance(out_pointwise, tuple)
    assert len(out_pointwise) == 4
    total_loss_pw, logs_pw, points, r_point = out_pointwise
    assert isinstance(total_loss_pw, torch.Tensor)
    assert total_loss_pw.shape == torch.Size([])
    assert isinstance(logs_pw, dict)
    assert points.shape == (trainer.n_f, 3)
    assert r_point.shape == (trainer.n_f,)

def test_some_values(trainer):
    cfg = trainer.config
    eps = torch.finfo(trainer.lb.dtype).eps * 100

    # test_for_bugs=True in fixture should override sampling sizes
    assert trainer.n_f == 10
    assert trainer.n_bc_inlet == 10
    assert trainer.n_bc_outlet == 10
    assert trainer.n_bc_wall == 10
    assert trainer.n_ic == 10
    assert trainer.resample_every == 25
    assert trainer.adaptive is True
    assert trainer.adaptive_start == 50

    # key scalar values should follow config
    assert trainer.w_phys == float(cfg["training"]["physics_weight"])
    assert trainer.w_bc == float(cfg["training"]["bc_weight"])
    assert trainer.w_ic == float(cfg["training"]["ic_weight"])
    assert trainer.sampling_type == cfg["sampling"]["type"]
    assert trainer.nondimensionlize == cfg["neural_network"]["nondimensionalize"]
    assert trainer.model.U == float(cfg["experiments"][cfg["experiment"]]["max_vel"])

    lb = trainer.lb
    ub = trainer.ub

    # boundary coordinates are fixed by construction
    assert torch.allclose(trainer.x_in, torch.full_like(lb[0]))
    assert torch.allclose(trainer.x_out, torch.full_like(ub[0]))
    assert torch.allclose(trainer.t_ic, torch.full_like(lb[2]))

    # inlet/outlet times are uniform and skip t=lb[2]
    t_in_expected = torch.linspace(lb[2], ub[2], trainer.n_bc_inlet + 1, device=trainer.device, dtype=trainer.dtype)[1:].reshape(-1, 1)
    t_out_expected = torch.linspace(lb[2], ub[2], trainer.n_bc_outlet + 1, device=trainer.device, dtype=trainer.dtype)[1:].reshape(-1, 1)
    assert torch.allclose(trainer.t_in, t_in_expected)
    assert torch.allclose(trainer.t_out, t_out_expected)

    # wall tensors are built as top-half then bottom-half with duplicated x,t
    n_half = trainer.n_bc_wall // 2
    assert torch.allclose(trainer.x_wall[:n_half], trainer.x_wall[n_half:])
    assert torch.allclose(trainer.t_wall[:n_half], trainer.t_wall[n_half:])

    r_top = trainer.radius_fn(trainer.x_wall[:n_half])
    r_bot = trainer.radius_fn(trainer.x_wall[n_half:])
    assert torch.allclose(trainer.y_wall[:n_half], r_top, atol=eps, rtol=0.0)
    assert torch.allclose(trainer.y_wall[n_half:], -r_bot, atol=eps, rtol=0.0)


def test_train_adam_only_tiny_run_changes_params(config, monkeypatch):
    _disable_eval_plotting(monkeypatch)
    cfg = deepcopy(config)
    cfg["test_run"] = False
    trainer = _make_tiny_trainer(
        cfg,
        adam_itt=2,
        lbfgs_itt=0,
        adaptive=False,
        resample_every=10,
        adaptive_start=100,
        log_every=1,
    )

    params_before = [p.detach().clone() for p in trainer.model.parameters()]
    history, terms = trainer.train()
    params_after = [p.detach().clone() for p in trainer.model.parameters()]

    assert all(len(x) == 2 for x in history)
    assert all(len(x) == 2 for x in terms)
    changed = any(not torch.equal(p0, p1) for p0, p1 in zip(params_before, params_after))
    assert changed, "Expected at least one model parameter to change after Adam steps"


def test_train_lbfgs_only_tiny_run_returns_valid_history(config, monkeypatch):
    _disable_eval_plotting(monkeypatch)
    cfg = deepcopy(config)
    cfg["test_run"] = False
    trainer = _make_tiny_trainer(
        cfg,
        adam_itt=0,
        lbfgs_itt=3,
        adaptive=False,
        resample_every=10,
        adaptive_start=100,
        log_every=1,
    )

    history, terms = trainer.train()
    assert all(len(x) == 3 for x in history)
    assert all(len(x) == 3 for x in terms)

    for seq in history:
        for val in seq:
            if isinstance(val, torch.Tensor):
                assert torch.isfinite(val).all()
            else:
                assert math.isfinite(float(val))

    for seq in terms:
        for val in seq:
            assert math.isfinite(float(val))


def test_train_resampling_schedule(config, monkeypatch):
    _disable_eval_plotting(monkeypatch)
    cfg = deepcopy(config)
    cfg["test_run"] = False
    trainer = _make_tiny_trainer(
        cfg,
        adam_itt=5,
        lbfgs_itt=0,
        adaptive=True,
        resample_every=2,
        adaptive_start=3,
        log_every=1,
    )

    calls = []

    def fake_resample_points(*, adaptive, points=None, losses=None, itt):
        calls.append({"adaptive": adaptive, "itt": itt, "points": points, "losses": losses})

    monkeypatch.setattr(trainer, "resample_points", fake_resample_points)
    trainer.train()

    assert [c["itt"] for c in calls] == [0, 2, 4]
    assert [c["adaptive"] for c in calls] == [False, False, True]
    assert all(c["itt"] % trainer.resample_every == 0 for c in calls)
    assert all((not c["adaptive"]) or (c["itt"] >= trainer.adaptive_start) for c in calls)
    assert all((not c["adaptive"]) or (c["points"] is not None and c["losses"] is not None) for c in calls)


def test_train_logging_cadence_robustness(config, monkeypatch):
    _disable_eval_plotting(monkeypatch)
    monkeypatch.setattr("builtins.print", lambda *args, **kwargs: None)
    cfg = deepcopy(config)
    cfg["test_run"] = False
    trainer = _make_tiny_trainer(
        cfg,
        adam_itt=2,
        lbfgs_itt=2,
        adaptive=False,
        resample_every=10,
        adaptive_start=100,
        log_every=1,
    )

    history, terms = trainer.train()
    assert all(len(x) == 4 for x in history)
    assert all(len(x) == 4 for x in terms)


def test_train_determinism_smoke_first_loss(config, monkeypatch):
    _disable_eval_plotting(monkeypatch)
    set_seed(123, deterministic=True)
    trainer_a = _make_tiny_trainer(
        config,
        adam_itt=2,
        lbfgs_itt=0,
        adaptive=False,
        resample_every=10,
        adaptive_start=100,
        log_every=1,
    )
    history_a, _ = trainer_a.train()
    first_a = float(history_a[0][0])

    set_seed(123, deterministic=True)
    trainer_b = _make_tiny_trainer(
        config,
        adam_itt=2,
        lbfgs_itt=0,
        adaptive=False,
        resample_every=10,
        adaptive_start=100,
        log_every=1,
    )
    history_b, _ = trainer_b.train()
    first_b = float(history_b[0][0])

    tol = 1e-10 if trainer_a.dtype == torch.float64 else 1e-6
    assert abs(first_a - first_b) <= tol
