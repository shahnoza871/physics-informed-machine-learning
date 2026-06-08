import pytest
import random
import numpy as np
import torch

from core.helpers import *

# --------------- testing for fixed seed -----------------------------------

def test_set_seed_reproducible_across_random_numpy_torch():
    set_seed(123, deterministic=True)
    py1 = random.random()
    np1 = np.random.rand(4)
    t1 = torch.rand(4)

    set_seed(123, deterministic=True)
    py2 = random.random()
    np2 = np.random.rand(4)
    t2 = torch.rand(4)

    assert py1 == py2
    assert np.allclose(np1, np2)
    assert torch.allclose(t1, t2)

def test_set_seed_changes_sequence_for_different_seed():
    set_seed(123)
    py1 = random.random()
    np1 = np.random.rand(4)
    t1 = torch.rand(4)

    set_seed(124)
    py2 = random.random()
    np2 = np.random.rand(4)
    t2 = torch.rand(4)

    assert not torch.allclose(t1, t2)
    assert not np.allclose(np1, np2)
    assert py1 != py2

# --------------------------- testing geometry -------------------------------------

def test_stenosis_geom_init_maps_inputs_correctly(geom_class, lb, ub):
    geom, p = geom_class
    L = float((ub[0] - lb[0]).item())
    assert geom.severity == pytest.approx(p["severity"])
    assert geom.x_center == pytest.approx(p["x_center"] * L + float(lb[0]))
    assert geom.width == pytest.approx(p["width"] * L)

def test_stenosis_geom_radius_shape_and_values(geom_class, lb, ub):
    geom, p = geom_class

    x = torch.tensor(
        [[float(lb[0].item())], [float(geom.x_center)], [float(ub[0].item())]],
        dtype=lb.dtype,
    )
    r = geom.radius(x)

    assert r.shape == x.shape
    assert torch.isfinite(r).all()

    # radius at stenosis center should be minimal and equal to R0 * (1 - severity)
    assert r[0].item() == pytest.approx(float(geom.ub[1]), rel=1e-6)
    assert r[2].item() == pytest.approx(float(geom.ub[1]), rel=1e-6)
    assert r[1].item() == pytest.approx(float(geom.R0 * (1.0 - geom.severity)), rel=1e-6)
    if p["severity"] > 0.0:
        assert r[1].item() < r[0].item()
        assert r[1].item() < r[2].item()
    else:
        assert r[0].item() == r[1].item()
        assert r[1].item() == r[2].item()
    assert torch.all(r > 0.0)

def test_stenosis_geom_wall_normals_shape_unit_and_direction(geom_class, lb, ub):
    geom, _ = geom_class

    x = torch.linspace(lb[0], ub[0], 9, dtype=lb.dtype).reshape(-1, 1)
    n_top = geom.wall_normal_top(x)
    n_bottom = geom.wall_normal_bottom(x)

    assert n_top.shape == (x.shape[0], 2)
    assert n_bottom.shape == (x.shape[0], 2)
    assert torch.isfinite(n_top).all()
    assert torch.isfinite(n_bottom).all()

    top_norm = torch.norm(n_top, dim=1)
    bottom_norm = torch.norm(n_bottom, dim=1)
    assert torch.allclose(top_norm, torch.ones_like(top_norm), atol=1e-6)
    assert torch.allclose(bottom_norm, torch.ones_like(bottom_norm), atol=1e-6)

    x_center = torch.tensor([[geom.x_center]], dtype=lb.dtype)
    n_top_center = geom.wall_normal_top(x_center).squeeze(0)
    n_bottom_center = geom.wall_normal_bottom(x_center).squeeze(0)
    assert torch.allclose(n_top_center, torch.tensor([0.0, 1.0], dtype=lb.dtype), atol=1e-6)
    assert torch.allclose(n_bottom_center, torch.tensor([0.0, -1.0], dtype=lb.dtype), atol=1e-6)

# ------------------------------ tesing BC & IC ---------------------------------

def test_simple_ic_u_v_shapes_types_and_values():
    x = torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float32)
    y = torch.tensor([[-0.5], [0.0], [0.5]], dtype=torch.float32)

    u, v = simple_ic_u_v(x, y)

    assert u.shape == y.shape
    assert v.shape == y.shape
    assert u.dtype == y.dtype
    assert v.dtype == y.dtype
    assert torch.all(u == 0.0)
    assert torch.all(v == 0.0)


def test_inlet_bc_u_v_shapes_types_and_values_with_broadcast():
    # x: (Nx,1), y: (1,Ny) to validate broadcast path.
    x = torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float32)
    y = torch.tensor([[-2.0, -1.0, 0.0, 1.0, 2.0]], dtype=torch.float32)
    U_max = 3.0

    def radius_fn(x_in: torch.Tensor) -> torch.Tensor:
        return torch.full_like(x_in, 2.0)

    u, v = inlet_bc_u_v(x, y, radius_fn, U_max)

    # u = U_max * (1 - (y/R)^2), clipped at 0.
    expected_row = torch.tensor([[0.0, 2.25, 3.0, 2.25, 0.0]], dtype=torch.float32)
    expected_u = expected_row.repeat(x.shape[0], 1)
    expected_v = torch.zeros_like(expected_u)

    assert u.shape == (x.shape[0], y.shape[1])
    assert v.shape == (x.shape[0], y.shape[1])
    assert u.dtype == x.dtype
    assert v.dtype == x.dtype
    assert torch.allclose(u, expected_u, atol=1e-7)
    assert torch.allclose(v, expected_v, atol=1e-7)
    assert torch.all(u >= 0.0)


def test_outlet_bc_p_shapes_types_and_values():
    x = torch.tensor([[0.0], [1.0], [2.0], [3.0]], dtype=torch.float32)
    y = torch.tensor([[-1.0], [-0.5], [0.5], [1.0]], dtype=torch.float32)
    t = torch.tensor([[0.1], [0.2], [0.3], [0.4]], dtype=torch.float32)

    p = outlet_bc_p(x, y, t)

    assert p.shape == x.shape
    assert p.dtype == x.dtype
    assert torch.all(p == 0.0)


def test_wall_bc_u_v_shapes_types_and_values():
    x = torch.tensor([[0.0], [1.0], [2.0], [3.0]], dtype=torch.float32)
    y = torch.tensor([[1.0], [-1.0], [1.0], [-1.0]], dtype=torch.float32)
    t = torch.tensor([[0.0], [0.2], [0.6], [1.0]], dtype=torch.float32)

    u, v = wall_bc_u_v(x, y, t)

    assert u.shape == x.shape
    assert v.shape == x.shape
    assert u.dtype == x.dtype
    assert v.dtype == x.dtype
    assert torch.all(u == 0.0)
    assert torch.all(v == 0.0)
