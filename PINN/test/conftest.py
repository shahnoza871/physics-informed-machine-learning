import pytest
import torch
from copy import deepcopy

from core.helpers import load_config
from core.model import PINN_NavierStokes
from core.train import Trainer
from core.data_sampling import sample_collocation
from core.helpers import set_seed, make_stenosis_geom, StenosisGeom 

@pytest.fixture
def config():
    return load_config()

@pytest.fixture
def ftype(config):
    return getattr(torch, str(config.get("ftype", "torch.float32")).split(".")[-1])

@pytest.fixture
def device():
    # if not torch.cuda.is_available():
    #     pytest.skip("CUDA not available")
    # return torch.device("cuda")

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

@pytest.fixture(autouse=True)
def fixed_seed(autouse=True, scope='function'):
    set_seed(42, deterministic=True)

@pytest.fixture
def lb(config, ftype):
    lb = torch.tensor(config.get("experiments").get(config.get("experiment")).get("lb"), dtype=ftype)
    assert lb.shape == torch.Size([3]), f'Expected lb is 3, got {lb.shape}'
    assert lb.dtype == ftype, f"Expected lb dtype is {ftype}, got {lb.dtype}"
    return lb

@pytest.fixture
def ub(config, ftype):
    ub = torch.tensor(config.get("experiments").get(config.get("experiment")).get("ub"), dtype=ftype)
    assert ub.shape == torch.Size([3]), f'Expected ub shape is 3, got {ub.shape}'
    assert ub.dtype == ftype, f"Expected ub dtype is {ftype}, got {ub.dtype}"
    return ub

@pytest.fixture
def net(config, lb, ub):
    assert (ub[0] - lb[0]).item() > 0, "ub[0] must be > lb[0] (L must be positive)"
    assert (ub[1] + lb[1]).item() == 0, "ub[1] - lb[1] must equal 0 (Y must be symmetric)"
    assert (ub[2] - lb[2]).item() > 0, "ub[2] must be > lb[2] (T must be positive)"

    return PINN_NavierStokes(
            lb=lb, 
            ub=ub,
            nu=float(config.get("experiments").get(config.get("experiment")).get("viscosity")),
            rho=float(config.get("experiments").get(config.get("experiment")).get("density")),
            max_vel=float(config.get("experiments").get(config.get("experiment")).get("max_vel")),
            nn_config=config.get("neural_network"),            
        )

SAMPLE_INPUT_CASES = [
    {"batch_size": 32, "severity": 0.5, "x_center": 0.7, "width": 0.2},
    {"batch_size": 64, "severity": 0.7, "x_center": 0.5, "width": 0.7},
    {"batch_size": 64, "severity": 0.1, "x_center": 0.45, "width": 0.5},
]

@pytest.fixture(params=SAMPLE_INPUT_CASES)
def sample_input(request, device, lb, ub):
    assert request.param["severity"] < 1.0
    geom = make_stenosis_geom(lb, ub, request.param["severity"], request.param["x_center"], request.param["width"])
    return sample_collocation(request.param["batch_size"], radius_fn=geom["radius"], device=device, lb=lb, ub=ub)

@pytest.fixture(params=SAMPLE_INPUT_CASES)
def geom_class(request, lb, ub):
    assert request.param["severity"] < 1.0
    geom = StenosisGeom(lb, ub, request.param["severity"], request.param["x_center"], request.param["width"])
    return geom, request.param

@pytest.fixture(params=SAMPLE_INPUT_CASES)
def trainer(request, config):

    cfg = deepcopy(config)
    cfg["test_for_bugs"] = True
    cfg["sampling"]["save_resampled_points_plot"] = False

    geom_params = {
        "severity": float(request.param["severity"]),
        "x_center": float(request.param["x_center"]),
        "width": float(request.param["width"]),
    }
    return Trainer(geom_params=geom_params, config=cfg)

# import sys
# import inspect

# print(inspect.currentframe().f_code.co_name)
# print("x type: ", x.type, "x shape: ", x.shape)
# print("y type: ", y.type, "y shape: ", y.shape)
# print("t type: ", t.type, "t shape: ", t.shape)
# sys.exit(0)