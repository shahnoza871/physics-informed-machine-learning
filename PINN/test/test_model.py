import pytest
import torch

from core.model import PINN_NavierStokes

def test_forward_shapes(net, sample_input, device):
    x, y, t = sample_input
    X = torch.cat([x, y, t], dim=1)

    net = net.to(device).eval()
    (x, y, t), (u, v, p), derivs = net(X, compute_gradients=False)

    N = X.shape[0]
    assert x.shape == (N, 1), f"Expected x.shape == (N, 1), got {x.shape}"
    assert y.shape == (N, 1), f"Expected y.shape == (N, 1), got {y.shape}"
    assert t.shape == (N, 1), f"Expected t.shape == (N, 1), got {t.shape}"

    assert u.shape == (N, 1), f"Expected u.shape == (N, 1), got {u.shape}"
    assert v.shape == (N, 1), f"Expected v.shape == (N, 1), got {v.shape}"
    assert p.shape == (N, 1), f"Expected p.shape == (N, 1), got {p.shape}"

    assert derivs is None
    assert torch.isfinite(u).all()
    assert torch.isfinite(v).all()
    assert torch.isfinite(p).all()
    assert torch.count_nonzero(u) > N/2
    assert torch.count_nonzero(v) > N/2  
    assert torch.count_nonzero(p) > N/2   

def test_forward_preserves_device_and_dtype(net, sample_input, device):
    x, y, t = sample_input
    X = torch.cat([x, y, t], dim=1).to(device=device, dtype=net.lb.dtype)

    net = net.to(device).eval()
    (x_out, y_out, t_out), (u, v, p), _ = net(X, compute_gradients=False)

    returned = (x_out, y_out, t_out, u, v, p)
    for tensor in returned:
        assert tensor.device == X.device
        assert tensor.dtype == X.dtype

def test_forward_with_nondimensionalize_false(config, lb, ub, sample_input, device):
    x, y, t = sample_input
    X = torch.cat([x, y, t], dim=1).to(device=device, dtype=lb.dtype)

    nn_config = {**config["neural_network"], "nondimensionalize": False}
    net = PINN_NavierStokes(
        lb=lb,
        ub=ub,
        nu=float(config["experiments"][config["experiment"]]["viscosity"]),
        rho=float(config["experiments"][config["experiment"]]["density"]),
        max_vel=float(config["experiments"][config["experiment"]]["max_vel"]),
        nn_config=nn_config,
    ).to(device).eval()

    (x_out, y_out, t_out), _, _ = net(X, compute_gradients=False)

    assert torch.allclose(x_out, X[:, 0:1])
    assert torch.allclose(y_out, X[:, 1:2])
    assert torch.allclose(t_out, X[:, 2:3])

def test_forward_with_nondimensionalize_true(config, lb, ub, sample_input, device):
    x, y, t = sample_input
    X = torch.cat([x, y, t], dim=1).to(device=device, dtype=lb.dtype)

    nn_config = {**config["neural_network"], "nondimensionalize": True}
    net = PINN_NavierStokes(
        lb=lb,
        ub=ub,
        nu=float(config["experiments"][config["experiment"]]["viscosity"]),
        rho=float(config["experiments"][config["experiment"]]["density"]),
        max_vel=float(config["experiments"][config["experiment"]]["max_vel"]),
        nn_config=nn_config,
    ).to(device).eval()

    (x_out, y_out, t_out), _, _ = net(X, compute_gradients=False)

    L = (ub[0] - lb[0]).to(device=device, dtype=lb.dtype)
    y0 = 0.5 * (lb[1] + ub[1]).to(device=device, dtype=lb.dtype)
    t_scale = torch.tensor(
        float(config["experiments"][config["experiment"]]["max_vel"]), device=device, dtype=lb.dtype
    ) / L

    x_min = float(lb[0] / L)
    x_max = float(ub[0] / L)
    y_min = float(lb[1] / L)
    y_max = float(ub[1] / L)
    t_min = float(lb[2] * t_scale)
    t_max = float(ub[2] * t_scale)

    x_in_range = (x_min <= x_out.view(-1)) & (x_out.view(-1) <= x_max)
    y_in_range = (y_min <= y_out.view(-1)) & (y_out.view(-1) <= y_max)
    t_in_range = (t_min <= t_out.view(-1)) & (t_out.view(-1) <= t_max)

    assert torch.all(x_in_range)
    assert torch.all(y_in_range)
    assert torch.all(t_in_range)

    # x_expected = (X[:, 0:1] - lb[0]) / L
    # y_expected = (X[:, 1:2] - y0) / L
    # t_expected = (X[:, 2:3] - lb[2]) * t_scale

    # assert torch.allclose(x_out, x_expected)
    # assert torch.allclose(y_out, y_expected)
    # assert torch.allclose(t_out, t_expected)

    # eps = torch.finfo(X.dtype).eps * 100
    # assert (x_out >= -eps).all() and (x_out <= 1.0 + eps).all()
    # y_min = (lb[1] - y0) / L
    # y_max = (ub[1] - y0) / L
    # t_max = (ub[2] - lb[2]) * t_scale
    # assert (y_out >= y_min - eps).all() and (y_out <= y_max + eps).all()
    # assert (t_out >= -eps).all() and (t_out <= t_max + eps).all()


def test_forward_with_gradients(net, sample_input, device):
    x, y, t = sample_input
    X = torch.cat([x, y, t], dim=1)

    net = net.to(device).eval()
    (_, _, _), (_, _, _), d = net(X, compute_gradients=True)

    expected = {"u_t","u_x","u_y","v_t","v_x","v_y","p_x","p_y","u_xx","u_yy","v_xx","v_yy"}
    assert expected.issubset(d.keys())

    N = X.shape[0]
    for k in expected:
        assert d[k].shape[0] == N
        assert torch.isfinite(d[k]).all()
        assert torch.count_nonzero(d[k]) > N/2

def test_pde_residual_contract(net, sample_input, device):
    x, y, t = sample_input
    X = torch.cat([x, y, t], dim=1)

    net = net.to(device).eval()
    f_u, f_v, _, terms = net.pde_residual(X)

    N = X.shape[0]
    assert f_u.shape == (N, 1)
    assert f_v.shape == (N, 1)
    assert torch.isfinite(f_u).all()
    assert torch.isfinite(f_v).all()
    assert torch.count_nonzero(f_v) > N/2
    assert torch.count_nonzero(f_u) > N/2

    expected_terms = {"u_t","v_t","conv_u","conv_v","p_x","p_y","lap_u","lap_v"}
    assert expected_terms.issubset(terms.keys())
    assert all(isinstance(terms[k], float) for k in expected_terms)

def test_init_reynolds_number(net):
    assert 300.0 <= net.Re <= 750.0

@pytest.mark.parametrize("bad_shape", [(8, 2), (8, 4), (8,)])
def test_invalid_input_shape_raises(net, device, bad_shape):
    X = torch.randn(*bad_shape, device=device, dtype=net.lb.dtype)
    net = net.to(device).eval()

    with pytest.raises((IndexError, RuntimeError, ValueError)):
        net(X, compute_gradients=False)
