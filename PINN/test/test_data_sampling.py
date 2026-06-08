from pathlib import Path

import torch
import pytest

from core.data_sampling import (
    fixed_sample,
    lhs_unit,
    sample_adaptive,
    sample_collocation,
    sample_lhs,
    sample_uniform,
    read_sample, 
)

from core.helpers import masks, make_stenosis_geom

# ----------------- testing sampling functions for training dataset -----------------

def _assert_xyz_contract(
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    *,
    n: int,
    lb: torch.Tensor,
    ub: torch.Tensor,
    device: torch.device,
    radius_fn,
) -> None:
    eps = torch.finfo(lb.dtype).eps * 100

    for tensor in (x, y, t):
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (n, 1)
        assert tensor.dtype == lb.dtype
        assert tensor.device == device
        assert torch.isfinite(tensor).all()

    assert torch.all(x >= lb[0] - eps)
    assert torch.all(x <= ub[0] + eps)
    assert torch.all(t >= lb[2] - eps)
    assert torch.all(t <= ub[2] + eps)

    r = radius_fn(x)
    assert torch.all(y >= -r - eps)
    assert torch.all(y <= r + eps)


def test_lhs_unit_shape_type_device_and_range(lb, device):
    n, d = 37, 3
    x = lhs_unit(n=n, d=d, device=device, dtype=lb.dtype)

    assert isinstance(x, torch.Tensor)
    assert x.shape == (n, d)
    assert x.dtype == lb.dtype
    assert x.device == device
    assert torch.isfinite(x).all()
    assert torch.all(x >= 0.0)
    assert torch.all(x <= 1.0)


def test_sample_uniform_shapes_and_types(lb, ub, device, geom_class):
    geom, _ = geom_class
    radius_fn = geom.radius
    n = 64
    x, y, t = sample_uniform(n, radius_fn, lb=lb, ub=ub, device=device)
    _assert_xyz_contract(x, y, t, n=n, lb=lb, ub=ub, device=device, radius_fn=radius_fn)


def test_sample_lhs_shapes_and_types(lb, ub, device, geom_class):
    geom, _ = geom_class
    radius_fn = geom.radius
    n = 64
    x, y, t = sample_lhs(n, radius_fn, lb=lb, ub=ub, device=device)
    _assert_xyz_contract(x, y, t, n=n, lb=lb, ub=ub, device=device, radius_fn=radius_fn)


def test_sample_adaptive_shapes_and_types(lb, ub, device, geom_class):
    geom, _ = geom_class
    radius_fn = geom.radius
    n_pool = 50
    x0, y0, t0 = sample_lhs(n_pool, radius_fn, lb=lb, ub=ub, device=device)
    points = torch.cat([x0, y0, t0], dim=1)
    scores = torch.linspace(0.1, 1.0, n_pool, device=device, dtype=lb.dtype)

    n = 35
    x, y, t = sample_adaptive(
        n,
        points=points,
        scores=scores,
        radius_fn=radius_fn,
        lb=lb,
        ub=ub,
        device=device,
        rand_frac=0.3,
    )
    _assert_xyz_contract(x, y, t, n=n, lb=lb, ub=ub, device=device, radius_fn=radius_fn)


def test_sample_adaptive_accepts_column_points_format(lb, ub, device, geom_class):
    geom, _ = geom_class
    radius_fn = geom.radius
    n_pool = 24
    x0, y0, t0 = sample_uniform(n_pool, radius_fn, lb=lb, ub=ub, device=device)
    points_n3 = torch.cat([x0, y0, t0], dim=1)
    points_3n1 = points_n3.reshape(-1, 1)
    scores = torch.ones(n_pool, device=device, dtype=lb.dtype)

    n = 16
    x, y, t = sample_adaptive(
        n,
        points=points_3n1,
        scores=scores,
        radius_fn=radius_fn,
        lb=lb,
        ub=ub,
        device=device,
    )
    _assert_xyz_contract(x, y, t, n=n, lb=lb, ub=ub, device=device, radius_fn=radius_fn)


def test_sample_adaptive_raises_for_bad_points_shape(lb, ub, device, geom_class):
    geom, _ = geom_class
    radius_fn = geom.radius
    bad_points = torch.randn(10, 2, device=device, dtype=lb.dtype)
    scores = torch.ones(10, device=device, dtype=lb.dtype)

    with pytest.raises(ValueError, match="points must have shape"):
        sample_adaptive(
            8,
            points=bad_points,
            scores=scores,
            radius_fn=radius_fn,
            lb=lb,
            ub=ub,
            device=device,
        )


def test_sample_adaptive_raises_for_mismatched_scores(lb, ub, device, geom_class):
    geom, _ = geom_class
    radius_fn = geom.radius
    points = torch.randn(10, 3, device=device, dtype=lb.dtype)
    scores = torch.ones(9, device=device, dtype=lb.dtype)

    with pytest.raises(ValueError, match="scores and points must have matching"):
        sample_adaptive(
            8,
            points=points,
            scores=scores,
            radius_fn=radius_fn,
            lb=lb,
            ub=ub,
            device=device,
        )


def test_sample_adaptive_raises_for_nonpositive_scores(lb, ub, device, geom_class):
    geom, _ = geom_class
    radius_fn = geom.radius
    points = torch.randn(10, 3, device=device, dtype=lb.dtype)
    scores = torch.zeros(10, device=device, dtype=lb.dtype)

    with pytest.raises(ValueError, match="all scores are <= 0"):
        sample_adaptive(
            8,
            points=points,
            scores=scores,
            radius_fn=radius_fn,
            lb=lb,
            ub=ub,
            device=device,
        )

@pytest.mark.parametrize("sampling_type", ["uniform", "lhs", " LHS "])
def test_sample_collocation_shapes_and_types(lb, ub, device, geom_class, sampling_type):
    geom, _ = geom_class
    radius_fn = geom.radius
    n = 48
    x, y, t = sample_collocation(
        n,
        radius_fn,
        lb=lb,
        ub=ub,
        device=device,
        sampling_type=sampling_type,
    )
    _assert_xyz_contract(x, y, t, n=n, lb=lb, ub=ub, device=device, radius_fn=radius_fn)

def test_sample_collocation_raises_for_unknown_type(lb, ub, device, geom_class):
    geom, _ = geom_class
    radius_fn = geom.radius
    with pytest.raises(ValueError, match="Unknown sampling type"):
        sample_collocation(
            12,
            radius_fn,
            lb=lb,
            ub=ub,
            device=device,
            sampling_type="not-a-sampler",
        )

# ----------------- testing fixed sample generation for evaluation dataset -----------------

SAMPLE_EXPERIMENTS = [
    {"experiment": "experiment_1"},
    {"experiment": "experiment_2"},
    {"experiment": "experiment_3"},
    {"experiment": "experiment_4"},
    {"experiment": "experiment_5"},
]

@pytest.fixture(params=SAMPLE_EXPERIMENTS)
def fixed_sample_input(request, config):
    exp = request.param["experiment"]
    x, y, t = fixed_sample(config, exp)
    return x, y, t, exp

def test_fixed_sample_shapes_and_types(fixed_sample_input, config):
    x, y, t, exp = fixed_sample_input
    assert isinstance(x, list)
    assert isinstance(y, list)
    assert isinstance(t, list)

    N = config["sampling"]["eval_nx"] * config["sampling"]["eval_ny"] * config["sampling"]["eval_nt"]
    assert len(x) == N, f"Expected {N} points, got {len(x)} for {exp}"
    assert len(x) == len(y) == len(t) > 0
    assert all(isinstance(xi, float) for xi in x)
    assert all(isinstance(yi, float) for yi in y)
    assert all(isinstance(ti, float) for ti in t)

def test_fixed_sample_ranges(fixed_sample_input, config):
    x, y, t, exp = fixed_sample_input

    phys = config["experiments"][exp]
    lb = phys["lb"]
    ub = phys["ub"]

    assert all(lb[0] <= xi <= ub[0] for xi in x), f"x values out of range for {exp}"
    assert all(lb[1] <= yi <= ub[1] for yi in y), f"y values out of range for {exp}"
    assert all(lb[2] <= ti <= ub[2] for ti in t), f"t values out of range for {exp}"

# @pytest.mark.skip(reason="Didn't ensure to make the fixed sample points cover all regions (IC, BC, interior)")
def test_fixed_sample_representative(fixed_sample_input, config):
    x, y, t, exp = fixed_sample_input

    phys = config["experiments"][exp]
    lb = phys["lb"]
    ub = phys["ub"]

    geom = make_stenosis_geom(
        lb=torch.tensor(phys["lb"], dtype=torch.float64),
        ub=torch.tensor(phys["ub"], dtype=torch.float64),
        severity=float(phys["stenosis_severity"]),
        x_center=float(phys["stenosis_center"]),
        width=float(phys["width"]),
    )
    radius_fn = geom["radius"]    

    ic_mask, inlet_mask, outlet_mask, top_wall_mask, bottom_wall_mask, interior_mask = masks(torch.tensor(x).reshape(-1, 1),
                                                                                             torch.tensor(y).reshape(-1, 1),
                                                                                             torch.tensor(t).reshape(-1, 1),
                                                                                             lb=lb,
                                                                                             ub=ub,
                                                                                             radius_fn=radius_fn)

    assert any(ic_mask), f"No points in initial condition region for {exp}"
    assert any(inlet_mask), f"No points in inlet region for {exp}"
    assert any(outlet_mask), f"No points in outlet region for {exp}"
    assert any(top_wall_mask), f"No points in top wall region for {exp}"
    assert any(bottom_wall_mask), f"No points in bottom wall region for {exp}"
    assert any(interior_mask), f"No points in interior region for {exp}"

def test_fixed_sample_read(fixed_sample_input, config):
    x_written, y_written, t_written, exp = fixed_sample_input
    x_read, y_read, t_read = read_sample(exp)

    assert x_written == x_read, f"x values mismatch for {exp}"
    assert y_written == y_read, f"y values mismatch for {exp}"
    assert t_written == t_read, f"t values mismatch for {exp}"