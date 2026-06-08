import torch
import torch.nn as nn
from typing import Any

from core.helpers import gradients

class FCN(nn.Module):
    """
    a fully connected neural network that takes
    (x, y, t) as an input and
    outputs (psi, p)

    its parameters aslo include
    number of hidden layers
    number of neurons per layer
    are passed from Trainer class in train.py
    and can be controled from configs.yaml 
    """

    def __init__(self, in_dim: int, out_dim: int, num_hidden: int, width: int):
        super().__init__()

        # assert in_dim == 3, f'Expected input size is 3, got {in_dim}'

        layers = [nn.Linear(in_dim, width), nn.Tanh()]
        for _ in range(num_hidden):
            layers.append(nn.Linear(width, width))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(width, out_dim))

        self.net = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self) -> None:
        
        for layer in self.net:
            if isinstance(layer, nn.Linear): 
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, X : torch.Tensor) -> torch.Tensor:
        return self.net(X)


class SteadyPINN_NavierStokes(nn.Module):
    def __init__(
        self,
        *,
        lb: torch.Tensor,
        ub: torch.Tensor,
        nu: float,
        rho: float,
        max_vel: float,
        spacial_unit: str,
        nn_config: dict[str, Any] = None,
    ):
        """
        lb = [x_min, y_min]
        ub = [x_max, y_max]

        """
        
        super().__init__()

        self.register_buffer("lb", lb.view(1, 2))
        self.register_buffer("ub", ub.view(1, 2))
        self.spacial_unit = str(spacial_unit)

        if self.spacial_unit == "m":
            self.nu = float(nu)
            self.rho = float(rho)
            self.U = float(max_vel)
        
        elif self.spacial_unit == "cm":
            self.nu = float(nu) * 1e-4
            self.rho = float(rho) * 1e-6
            self.U = float(max_vel) * 1e2

        elif self.spacial_unit == "mm":
            self.nu = float(nu) * 1e-6
            self.rho = float(rho) * 1e-9
            self.U = float(max_vel) * 1e3
        else:
            raise ValueError(
                f"Unsupported spacial_unit={self.spacial_unit!r}. Expected one of: 'm', 'cm', 'mm'."
            )

        self.L = float((ub[0] - lb[0]).item())
        self.R = float(abs(float(lb[1].item())))

        self.Re = self.U * self.L / self.nu

        self.nn_config = nn_config

        if self.nn_config.get("type") == "FCN":
            self.net = FCN(
                in_dim=self.nn_config.get("input_size"),
                out_dim=self.nn_config.get("output_size"), # in case of steady, input size is 2
                num_hidden=self.nn_config.get("num_layers"),
                width=self.nn_config.get("neurons_per_layer"),
            )
            self.net = self.net.to(dtype=lb.dtype)
        # else:
        #     raise ValueError(f"Unsupported neural network type: {self.nn_config.get("type")!r}")

    def forward(self, X: torch.Tensor # of shape (N, 3)
                , *
                , compute_gradients: bool = False):
        """
        return (u*, v*, p*, derivs or None)
        """
        X = X.to(device=self.lb.device, dtype=self.lb.dtype)
        X = X.detach().clone().requires_grad_(True)
        x, y = X.split(1, dim=1)

        out = self.net(torch.cat([x, y], dim=1))  # (N,2)

        psi = out[:, 0:1]
        p = out[:, 1:2]

        u = gradients(psi, y)
        v = -gradients(psi, x)

        coords = (x, y)
        dx = x
        dy = y

        if not compute_gradients:
            return coords, (u, v, p), None

        derivs = {
            "u_x": gradients(u, dx),
            "u_y": gradients(u, dy),
            "v_x": gradients(v, dx),
            "v_y": gradients(v, dy),
        }
        derivs["u_xx"] = gradients(derivs["u_x"], dx)
        derivs["u_yy"] = gradients(derivs["u_y"], dy)
        derivs["v_xx"] = gradients(derivs["v_x"], dx)
        derivs["v_yy"] = gradients(derivs["v_y"], dy)
        derivs["p_x"] = gradients(p, dx)
        derivs["p_y"] = gradients(p, dy)

        return coords, (u, v, p), derivs
    
    def pde_residual(self, X: torch.Tensor):
        """
        return momentum residuals (f_u, f_v) in nondimensional form.
        return output values u, v, p and their relevant derivatives for ALL points (x, y, t).
        return means of momentum equation terms for logging (during training to see the value of error relative to output).
        """

        xy, (u, v, p), d = self.forward(X, compute_gradients=True)
        # assert d is not None

        u_x = d["u_x"]
        u_y = d["u_y"]
        v_x = d["v_x"]
        v_y = d["v_y"]
        p_x = d["p_x"]
        p_y = d["p_y"]
        u_xx = d["u_xx"]
        u_yy = d["u_yy"]
        v_xx = d["v_xx"]
        v_yy = d["v_yy"]

        conv_u = u * u_x + v * u_y
        conv_v = u * v_x + v * v_y

        # print("REYNOLDS: ", self.U*self.L/self.nu)

        f_u = conv_u + (1/self.rho)*p_x - self.nu * (u_xx + u_yy)
        f_v = conv_v + (1/self.rho)*p_y - self.nu * (v_xx + v_yy)
            
        # Useful scalar diagnostics for logging
        terms = {
            "conv_u": float(conv_u.abs().mean().item()),
            "conv_v": float(conv_v.abs().mean().item()),
            "p_x": float(p_x.abs().mean().item()),
            "p_y": float(p_y.abs().mean().item()),
            "lap_u": float((u_xx + u_yy).abs().mean().item()),
            "lap_v": float((v_xx + v_yy).abs().mean().item()),
        }
        
        return f_u, f_v, (xy, u, v, p, d), terms


class PINN_NavierStokes(nn.Module):
    """
    taking (x, y, t) -> (x*, y*, t*) as an input and
    using self.model NN to get (psi*, p) it
    transforms them into (u*, v*, p*) and
    computes derivatives
    momentum equations' residuals and
    returns nondimensionalized poitwise inputs and outputs as well as
    information necessary for computing physics losses
    """

    def __init__(
        self,
        *,
        lb: torch.Tensor,
        ub: torch.Tensor,
        nu: float,
        rho: float,
        max_vel: float,
        spacial_unit: str,
        nn_config: dict[str, Any] = None,
    ):
        
        super().__init__()

        # assert lb.dtype == torch.float32 and ub.dtype == torch.float32, f'Expected lb and ub type is float32, got {lb.dtype, ub.dtype}'
        # assert lb.shape == torch.Size([3]) and ub.shape == torch.Size([3]), f'Expected lb and ub shape is 3, got {lb.shape, ub.shape}'
        # assert (ub[0] - lb[0]).item() > 0, "ub[0] must be > lb[0] (L must be positive)"
        # assert (ub[1] + lb[1]).item() == 0, "ub[1] - lb[1] must equal 0 (Y must be symmetric)"
        # assert (ub[2] - lb[2]).item() > 0, "ub[2] must be > lb[2] (T must be positive)"

        self.register_buffer("lb", lb.view(1, 3))
        self.register_buffer("ub", ub.view(1, 3))
        self.spacial_unit = str(spacial_unit)

        if self.spacial_unit == "m":
            self.nu = float(nu)
            self.rho = float(rho)
            self.U = float(max_vel)
        
        elif self.spacial_unit == "cm":
            self.nu = float(nu) * 1e-4
            self.rho = float(rho) * 1e-6
            self.U = float(max_vel) * 1e2
            
        elif self.spacial_unit == "mm":
            self.nu = float(nu) * 1e-6
            self.rho = float(rho) * 1e-9
            self.U = float(max_vel) * 1e3
        
        self.L = float((ub[0] - lb[0]).item())
        self.R = float(abs(float(lb[1].item())))

        self.Re = self.U * self.L / self.nu

        self.nn_config = nn_config

        if self.nn_config.get("type") == "FCN":
            self.net = FCN(
                in_dim=self.nn_config.get("input_size"),
                out_dim=self.nn_config.get("output_size"),
                num_hidden=self.nn_config.get("num_layers"),
                width=self.nn_config.get("neurons_per_layer"),
            )
            self.net = self.net.to(dtype=lb.dtype)
        # else:
        #     raise ValueError(f"Unsupported neural network type: {self.nn_config.get("type")!r}")
    
    def nondimensionalize(self, x, y, t):

        # unittest that x, y, t are of proper type and shape
        x0 = self.lb[:, 0]
        y0 = 0.5 * (self.lb[:, 1] + self.ub[:, 1])   # centerline
        t0 = self.lb[:, 2]

        x_star = (x - x0) / self.L
        y_star = (y - y0) / self.L
        t_star = (t - t0) * (self.U / self.L)
        return x_star, y_star, t_star
    
    def forward(self, X: torch.Tensor # of shape (N, 3)
                , *
                , compute_gradients: bool = False):
        """
        return (u*, v*, p*, derivs or None)
        """
        X = X.to(device=self.lb.device, dtype=self.lb.dtype)
        X = X.detach().clone().requires_grad_(True)
        x, y, t = X.split(1, dim=1)

        if self.nn_config.get("nondimensionalize"):
            x_star, y_star, t_star = self.nondimensionalize(x, y, t)
            X_in = torch.cat([x_star, y_star, t_star], dim=1)
            out = self.net(X_in)
            psi = out[:, 0:1]
            p = out[:, 1:2]

            u = gradients(psi, y_star)
            v = -gradients(psi, x_star)
            coords = (x_star, y_star, t_star)
            dx = x_star
            dy = y_star
            dt = t_star

        else:
            out = self.net(torch.cat([x, y, t], dim=1))  # (N,2)

            psi = out[:, 0:1]
            p = out[:, 1:2]

            u = gradients(psi, y)
            v = -gradients(psi, x)

            coords = (x, y, t)
            dx = x
            dy = y
            dt = t


        if not compute_gradients:
            return coords, (u, v, p), None

        # derivatives w.r.t nondim coordinates
        derivs = {
            "u_t": gradients(u, dt),
            "u_x": gradients(u, dx),
            "u_y": gradients(u, dy),
            "v_t": gradients(v, dt),
            "v_x": gradients(v, dx),
            "v_y": gradients(v, dy),
        }
        derivs["u_xx"] = gradients(derivs["u_x"], dx)
        derivs["u_yy"] = gradients(derivs["u_y"], dy)
        derivs["v_xx"] = gradients(derivs["v_x"], dx)
        derivs["v_yy"] = gradients(derivs["v_y"], dy)
        derivs["p_x"] = gradients(p, dx)
        derivs["p_y"] = gradients(p, dy)

        return coords, (u, v, p), derivs

    def pde_residual(self, X: torch.Tensor):
        """
        return momentum residuals (f_u, f_v) in nondimensional form.
        return output values u, v, p and their relevant derivatives for ALL points (x, y, t).
        return means of momentum equation terms for logging (during training to see the value of error relative to output).
        """

        xyz, (u, v, p), d = self.forward(X, compute_gradients=True)
        # assert d is not None

        u_t = d["u_t"]
        u_x = d["u_x"]
        u_y = d["u_y"]
        v_t = d["v_t"]
        v_x = d["v_x"]
        v_y = d["v_y"]
        p_x = d["p_x"]
        p_y = d["p_y"]
        u_xx = d["u_xx"]
        u_yy = d["u_yy"]
        v_xx = d["v_xx"]
        v_yy = d["v_yy"]

        conv_u = u * u_x + v * u_y
        conv_v = u * v_x + v * v_y

        if self.nn_config.get("nondimensionalize"):

            inv_re = 1.0 / self.Re
        
            # nondimensional momentum residuals
            f_u = u_t + conv_u + p_x - inv_re * (u_xx + u_yy)
            f_v = v_t + conv_v + p_y - inv_re * (v_xx + v_yy)

        else:

            # print("REYNOLDS: ", self.U*self.L/self.nu)

            # nondimensional momentum residuals
            f_u = u_t + conv_u + (1/self.rho)*p_x - self.nu * (u_xx + u_yy)
            f_v = v_t + conv_v + (1/self.rho)*p_y - self.nu * (v_xx + v_yy)
            
        # Useful scalar diagnostics for logging
        terms = {
            "u_t": float(u_t.abs().mean().item()),
            "v_t": float(v_t.abs().mean().item()),
            "conv_u": float(conv_u.abs().mean().item()),
            "conv_v": float(conv_v.abs().mean().item()),
            "p_x": float(p_x.abs().mean().item()),
            "p_y": float(p_y.abs().mean().item()),
            "lap_u": float((u_xx + u_yy).abs().mean().item()),
            "lap_v": float((v_xx + v_yy).abs().mean().item()),
        }
        
        return f_u, f_v, (xyz, u, v, p, d), terms

# Unit tests to implement
# check shapes
# check scales
