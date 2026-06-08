from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.init as init
from torch.utils.data import DataLoader, Dataset


ERR_MESSAGE_JOINT = "The geometry is not closed!"
ERR_MESSAGE_PARALLEL = "The parallel sides do not have the same number of node!"
ERR_MESSAGE_XY_SHAPE = "The x y shapes do not have match each other!"
ARROW = "====>"
CLOW = "green"
CUP = "blue"
CRIGHT = "red"
CLEFT = "orange"
CINTERNAL = "black"


def np2cuda(my_list: Iterable[torch.Tensor], device: torch.device) -> List[torch.Tensor]:
    """Move a sequence of tensors to device."""
    return [item.to(device) for item in my_list]


def to4DTensor(my_list: Iterable, device: torch.device) -> List[torch.Tensor]:

    converted: List[torch.Tensor] = []
    for item in my_list:
        if torch.is_tensor(item):
            tensor = item.clone().detach()
        else:
            tensor = torch.as_tensor(item)
        if tensor.ndim == 3:
            tensor = tensor.reshape(tensor.shape[0], 1, tensor.shape[1], tensor.shape[2])
        converted.append(tensor.float().to(device))
    return converted


def check_geo(left_x, left_y, right_x, right_y, low_x, low_y, up_x, up_y, tol_joint):

    print(ARROW + "Check bc nodes!")
    assert (
        len(left_x.shape)
        == len(left_y.shape)
        == len(right_x.shape)
        == len(right_y.shape)
        == len(low_x.shape)
        == len(low_y.shape)
        == len(up_x.shape)
        == len(up_y.shape)
        == 1
    ), "all left(right)X(Y) must be 1d vector!"
    assert np.abs(left_x[0] - low_x[0]) < tol_joint, ERR_MESSAGE_JOINT
    assert np.abs(left_x[-1] - up_x[0]) < tol_joint, ERR_MESSAGE_JOINT
    assert np.abs(right_x[0] - low_x[-1]) < tol_joint, ERR_MESSAGE_JOINT
    assert np.abs(right_x[-1] - up_x[-1]) < tol_joint, ERR_MESSAGE_JOINT
    assert np.abs(left_y[0] - low_y[0]) < tol_joint, ERR_MESSAGE_JOINT
    assert np.abs(left_y[-1] - up_y[0]) < tol_joint, ERR_MESSAGE_JOINT
    assert np.abs(right_y[0] - low_y[-1]) < tol_joint, ERR_MESSAGE_JOINT
    assert np.abs(right_y[-1] - up_y[-1]) < tol_joint, ERR_MESSAGE_JOINT
    assert left_x.shape == left_y.shape == right_x.shape == right_y.shape, ERR_MESSAGE_PARALLEL
    assert up_x.shape == up_y.shape == low_x.shape == low_y.shape, ERR_MESSAGE_PARALLEL
    print(ARROW + "BC nodes pass!")


def plot_bc(ax, x, y):
    ax.plot(x[:, 0], y[:, 0], "-o", color=CLEFT, label="left")
    ax.plot(x[:, -1], y[:, -1], "-o", color=CRIGHT, label="right")
    ax.plot(x[0, :], y[0, :], "-o", color=CLOW, label="low")
    ax.plot(x[-1, :], y[-1, :], "-o", color=CUP, label="up")
    return ax


def plot_mesh(ax, x, y, width=0.05):
    ny, nx = x.shape
    for j in range(nx):
        ax.plot(x[:, j], y[:, j], color=CINTERNAL, linewidth=width)
    for i in range(ny):
        ax.plot(x[i, :], y[i, :], color=CINTERNAL, linewidth=width)
    return ax


def set_axis_label(ax, domain_type: str):
    if domain_type == "p":
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
    elif domain_type == "r":
        ax.set_xlabel(r"$\xi$")
        ax.set_ylabel(r"$\eta$")
    else:
        raise ValueError("The axis type only can be reference or physical")


def elliptic_map(x, y, h, tol):

    eps = 2.2e-16
    assert x.shape == y.shape, ERR_MESSAGE_XY_SHAPE
    ny, nx = x.shape
    ite = 1
    A = np.ones([ny - 2, nx - 2])
    B = A
    C = A
    while True:
        X = (
            A * (x[2:, 1:-1] + x[0:-2, 1:-1])
            + C * (x[1:-1, 2:] + x[1:-1, 0:-2])
            - B
            / 2
            * (x[2:, 2:] + x[0:-2, 0:-2] - x[2:, 0:-2] - x[0:-2, 2:])
        ) / 2 / (A + C)
        Y = (
            A * (y[2:, 1:-1] + y[0:-2, 1:-1])
            + C * (y[1:-1, 2:] + y[1:-1, 0:-2])
            - B
            / 2
            * (y[2:, 2:] + y[0:-2, 0:-2] - y[2:, 0:-2] - y[0:-2, 2:])
        ) / 2 / (A + C)
        err = np.max(np.max(np.abs(x[1:-1, 1:-1] - X))) + np.max(
            np.max(np.abs(y[1:-1, 1:-1] - Y))
        )
        x[1:-1, 1:-1] = X
        y[1:-1, 1:-1] = Y
        A = ((x[1:-1, 2:] - x[1:-1, 0:-2]) / 2 / h) ** 2 + (
            (y[1:-1, 2:] - y[1:-1, 0:-2]) / 2 / h
        ) ** 2 + eps
        B = (
            (x[2:, 1:-1] - x[0:-2, 1:-1])
            / 2
            / h
            * (x[1:-1, 2:] - x[1:-1, 0:-2])
            / 2
            / h
            + (y[2:, 1:-1] - y[0:-2, 1:-1])
            / 2
            / h
            * (y[1:-1, 2:] - y[1:-1, 0:-2])
            / 2
            / h
            + eps
        )
        C = ((x[2:, 1:-1] - x[0:-2, 1:-1]) / 2 / h) ** 2 + (
            (y[2:, 1:-1] - y[0:-2, 1:-1]) / 2 / h
        ) ** 2 + eps
        if err < tol:
            print("The mesh generation reaches convergence!")
            break
        if ite > 50000:
            print("The mesh generation did not converge within 50000 iterations. Current residual:")
            print(err)
            break
        ite += 1
    return x, y


def gen_e2vcg(x):
    nelemx = x.shape[1] - 1
    nelemy = x.shape[0] - 1
    nelem = nelemx * nelemy
    nnx = x.shape[1]
    e2vcg = np.zeros([4, nelem])
    for j in range(nelemy):
        for i in range(nelemx):
            e2vcg[:, j * nelemx + i] = np.asarray(
                [j * nnx + i, j * nnx + i + 1, (j + 1) * nnx + i, (j + 1) * nnx + i + 1]
            )
    return e2vcg.astype("int")


def visualize_2d(ax, x, y, u, colorbar_position="vertical", colorlimit=None):
    xdg0 = np.vstack([x.flatten(order="C"), y.flatten(order="C")])
    udg0 = u.flatten(order="C")
    idx = np.asarray([0, 1, 3, 2])
    nelem = (x.shape[0] - 1) * (x.shape[1] - 1)
    e2vcg0 = gen_e2vcg(x)
    udg_ref = udg0[e2vcg0]
    cmap = matplotlib.cm.coolwarm
    polygon_list = []
    for i in range(nelem):
        polygon_list.append(Polygon(xdg0[:, e2vcg0[idx, i]].T))
    polygon_ensemble = PatchCollection(polygon_list, cmap=cmap, alpha=1)
    polygon_ensemble.set_edgecolor("face")
    polygon_ensemble.set_array(np.mean(udg_ref, axis=0))
    if colorlimit is not None:
        polygon_ensemble.set_clim(colorlimit)
    ax.add_collection(polygon_ensemble)
    ax.set_xlim(np.min(xdg0[0, :]), np.max(xdg0[0, :]))
    ax.set_ylim(np.min(xdg0[1, :]), np.max(xdg0[1, :]))
    cbar = plt.colorbar(polygon_ensemble, orientation=colorbar_position)
    return ax, cbar


class HCubeMesh(object):
    def __init__(
        self,
        left_x,
        left_y,
        right_x,
        right_y,
        low_x,
        low_y,
        up_x,
        up_y,
        h,
        plot_flag=False,
        save_flag=False,
        save_dir="./mesh.png",
        tol_mesh=1e-8,
        tol_joint=1e-6,
    ):
        self.h = h
        self.tolMesh = tol_mesh
        self.tolJoint = tol_joint
        self.plotFlag = plot_flag
        self.saveFlag = save_flag
        check_geo(left_x, left_y, right_x, right_y, low_x, low_y, up_x, up_y, tol_joint)
        self.ny = left_x.shape[0]
        self.nx = up_x.shape[0]

        # Start from a transfinite-interpolation initial mesh rather than zeros.
        # This preserves the notebook geometry but makes elliptic-map convergence much faster.
        s = np.linspace(0.0, 1.0, self.nx)[None, :]
        t = np.linspace(0.0, 1.0, self.ny)[:, None]
        self.x = (
            (1.0 - s) * left_x[:, None]
            + s * right_x[:, None]
            + (1.0 - t) * low_x[None, :]
            + t * up_x[None, :]
            - (
                (1.0 - s) * (1.0 - t) * left_x[0]
                + s * (1.0 - t) * right_x[0]
                + (1.0 - s) * t * left_x[-1]
                + s * t * right_x[-1]
            )
        )
        self.y = (
            (1.0 - s) * left_y[:, None]
            + s * right_y[:, None]
            + (1.0 - t) * low_y[None, :]
            + t * up_y[None, :]
            - (
                (1.0 - s) * (1.0 - t) * left_y[0]
                + s * (1.0 - t) * right_y[0]
                + (1.0 - s) * t * left_y[-1]
                + s * t * right_y[-1]
            )
        )
        # Re-impose boundaries exactly after interpolation.
        self.x[:, 0] = left_x
        self.y[:, 0] = left_y
        self.x[:, -1] = right_x
        self.y[:, -1] = right_y
        self.x[0, :] = low_x
        self.y[0, :] = low_y
        self.x[-1, :] = up_x
        self.y[-1, :] = up_y
        self.x, self.y = elliptic_map(self.x, self.y, self.h, self.tolMesh)

        eta, xi = np.meshgrid(
            np.linspace(0, self.ny - 1, self.ny),
            np.linspace(0, self.nx - 1, self.nx),
            sparse=False,
            indexing="ij",
        )
        self.xi = xi * h
        self.eta = eta * h

        if plot_flag or save_flag:
            fig = plt.figure(figsize=(30, 3))
            ax = plt.subplot(2, 1, 1)
            plot_bc(ax, self.x, self.y)
            plot_mesh(ax, self.x, self.y)
            set_axis_label(ax, "p")
            ax.set_title("Physical Domain Mesh")
            ax = plt.subplot(2, 2, 3)
            plot_bc(ax, self.xi, self.eta)
            plot_mesh(ax, self.xi, self.eta)
            set_axis_label(ax, "r")
            ax.set_title("Reference Domain Mesh")
            fig.tight_layout(pad=1)
            if save_flag:
                Path(save_dir).parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_dir, bbox_inches="tight", dpi=200)
            if plot_flag:
                plt.show()
            plt.close(fig)

        self.dxdxi = (self.x[1:-1, 2:] - self.x[1:-1, 0:-2]) / 2 / self.h
        self.dydxi = (self.y[1:-1, 2:] - self.y[1:-1, 0:-2]) / 2 / self.h
        self.dxdeta = (self.x[2:, 1:-1] - self.x[0:-2, 1:-1]) / 2 / self.h
        self.dydeta = (self.y[2:, 1:-1] - self.y[0:-2, 1:-1]) / 2 / self.h
        self.J = self.dxdxi * self.dydeta - self.dxdeta * self.dydxi
        self.Jinv = 1 / self.J

        dxdxi_ho_internal = (-self.x[:, 4:] + 8 * self.x[:, 3:-1] - 8 * self.x[:, 1:-3] + self.x[:, 0:-4]) / 12 / self.h
        dydxi_ho_internal = (-self.y[:, 4:] + 8 * self.y[:, 3:-1] - 8 * self.y[:, 1:-3] + self.y[:, 0:-4]) / 12 / self.h
        dxdeta_ho_internal = (-self.x[4:, :] + 8 * self.x[3:-1, :] - 8 * self.x[1:-3, :] + self.x[0:-4, :]) / 12 / self.h
        dydeta_ho_internal = (-self.y[4:, :] + 8 * self.y[3:-1, :] - 8 * self.y[1:-3, :] + self.y[0:-4, :]) / 12 / self.h

        dxdxi_ho_left = (-11 * self.x[:, 0:-3] + 18 * self.x[:, 1:-2] - 9 * self.x[:, 2:-1] + 2 * self.x[:, 3:]) / 6 / self.h
        dxdxi_ho_right = (11 * self.x[:, 3:] - 18 * self.x[:, 2:-1] + 9 * self.x[:, 1:-2] - 2 * self.x[:, 0:-3]) / 6 / self.h
        dydxi_ho_left = (-11 * self.y[:, 0:-3] + 18 * self.y[:, 1:-2] - 9 * self.y[:, 2:-1] + 2 * self.y[:, 3:]) / 6 / self.h
        dydxi_ho_right = (11 * self.y[:, 3:] - 18 * self.y[:, 2:-1] + 9 * self.y[:, 1:-2] - 2 * self.y[:, 0:-3]) / 6 / self.h

        dxdeta_ho_low = (-11 * self.x[0:-3, :] + 18 * self.x[1:-2, :] - 9 * self.x[2:-1, :] + 2 * self.x[3:, :]) / 6 / self.h
        dxdeta_ho_up = (11 * self.x[3:, :] - 18 * self.x[2:-1, :] + 9 * self.x[1:-2, :] - 2 * self.x[0:-3, :]) / 6 / self.h
        dydeta_ho_low = (-11 * self.y[0:-3, :] + 18 * self.y[1:-2, :] - 9 * self.y[2:-1, :] + 2 * self.y[3:, :]) / 6 / self.h
        dydeta_ho_up = (11 * self.y[3:, :] - 18 * self.y[2:-1, :] + 9 * self.y[1:-2, :] - 2 * self.y[0:-3, :]) / 6 / self.h

        self.dxdxi_ho = np.zeros(self.x.shape)
        self.dxdxi_ho[:, 2:-2] = dxdxi_ho_internal
        self.dxdxi_ho[:, 0:2] = dxdxi_ho_left[:, 0:2]
        self.dxdxi_ho[:, -2:] = dxdxi_ho_right[:, -2:]

        self.dydxi_ho = np.zeros(self.y.shape)
        self.dydxi_ho[:, 2:-2] = dydxi_ho_internal
        self.dydxi_ho[:, 0:2] = dydxi_ho_left[:, 0:2]
        self.dydxi_ho[:, -2:] = dydxi_ho_right[:, -2:]

        self.dxdeta_ho = np.zeros(self.x.shape)
        self.dxdeta_ho[2:-2, :] = dxdeta_ho_internal
        self.dxdeta_ho[0:2, :] = dxdeta_ho_low[0:2, :]
        self.dxdeta_ho[-2:, :] = dxdeta_ho_up[-2:, :]

        self.dydeta_ho = np.zeros(self.y.shape)
        self.dydeta_ho[2:-2, :] = dydeta_ho_internal
        self.dydeta_ho[0:2, :] = dydeta_ho_low[0:2, :]
        self.dydeta_ho[-2:, :] = dydeta_ho_up[-2:, :]

        self.J_ho = self.dxdxi_ho * self.dydeta_ho - self.dxdeta_ho * self.dydxi_ho
        self.Jinv_ho = 1 / self.J_ho


# Backward-compatible alias for the original notebook name.
hcubeMesh = HCubeMesh


def profile(x: torch.Tensor, x_center, half_width) -> torch.Tensor:
    """Cosine stenosis profile: 1 at center and 0 outside the stenosis window."""
    u = (x - x_center) / half_width
    inside = u.abs() <= 1.0
    prof_inside = 0.5 * (1.0 + torch.cos(torch.pi * u))
    return torch.where(inside, prof_inside, torch.zeros_like(x))


def radius(x: torch.Tensor, R0, severity, x_center, half_width) -> torch.Tensor:
    return R0 * (1.0 - severity * profile(x, x_center, half_width))


def build_structured_stenosis_boundaries(nx, ny, lb, ub, R0, severity, x_center, half_width):
    lb_t = torch.as_tensor(lb, dtype=torch.float64)
    ub_t = torch.as_tensor(ub, dtype=torch.float64)

    left_radius = radius(torch.tensor([[lb_t[0]]], dtype=torch.float64), R0, severity, x_center, half_width).item()
    right_radius = radius(torch.tensor([[ub_t[0]]], dtype=torch.float64), R0, severity, x_center, half_width).item()

    left_y = torch.linspace(-left_radius, left_radius, ny, dtype=torch.float64)
    left_x = torch.full((ny,), float(lb_t[0]), dtype=torch.float64)

    right_y = torch.linspace(-right_radius, right_radius, ny, dtype=torch.float64)
    right_x = torch.full((ny,), float(ub_t[0]), dtype=torch.float64)

    low_x = torch.linspace(float(lb_t[0]), float(ub_t[0]), nx, dtype=torch.float64)
    low_y = -radius(low_x.view(-1, 1), R0, severity, x_center, half_width).view(-1)

    up_x = torch.linspace(float(lb_t[0]), float(ub_t[0]), nx, dtype=torch.float64)
    up_y = radius(up_x.view(-1, 1), R0, severity, x_center, half_width).view(-1)

    return (
        left_x.detach().cpu().numpy(),
        left_y.detach().cpu().numpy(),
        right_x.detach().cpu().numpy(),
        right_y.detach().cpu().numpy(),
        low_x.detach().cpu().numpy(),
        low_y.detach().cpu().numpy(),
        up_x.detach().cpu().numpy(),
        up_y.detach().cpu().numpy(),
    )


# Backward-compatible misspelling from the notebook.
build_structured_stenosis_bounderies = build_structured_stenosis_boundaries


class VaryGeoDatasetPairedSolution(Dataset):

    def __init__(self, mesh_list, solution_list=None):
        self.MeshList = mesh_list
        self.SolutionList = solution_list

    def __len__(self):
        return len(self.MeshList)

    def __getitem__(self, idx):
        mesh = self.MeshList[idx]
        x = mesh.x
        y = mesh.y
        xi = mesh.xi
        eta = mesh.eta
        J = mesh.J_ho
        Jinv = mesh.Jinv_ho
        dxdxi = mesh.dxdxi_ho
        dydxi = mesh.dydxi_ho
        dxdeta = mesh.dxdeta_ho
        dydeta = mesh.dydeta_ho
        coord = np.zeros([2, x.shape[0], x.shape[1]])
        coord[0, :, :] = x
        coord[1, :, :] = y
        invariant_input = np.zeros([2, J.shape[0], J.shape[1]])
        invariant_input[0, :, :] = J
        invariant_input[1, :, :] = Jinv

        if self.SolutionList is None:
            u_true = np.asarray(0.0, dtype=np.float32)
            v_true = np.asarray(0.0, dtype=np.float32)
            p_true = np.asarray(0.0, dtype=np.float32)
        else:
            solution = self.SolutionList[idx]
            u_true = solution[:, :, 0]
            v_true = solution[:, :, 1]
            p_true = solution[:, :, 2]

        return [
            invariant_input,
            coord,
            xi,
            eta,
            J,
            Jinv,
            dxdxi,
            dydxi,
            dxdeta,
            dydeta,
            u_true,
            v_true,
            p_true,
        ]


# Backward-compatible alias for the original notebook class name.
VaryGeoDataset_PairedSolution = VaryGeoDatasetPairedSolution


def build_mesh_from_config(config: dict, output_dir: Path | str | None = None) -> HCubeMesh:
    mesh_cfg = config["mesh"]
    output_dir = Path(output_dir or config.get("output_dir", "predictions"))
    h = float(mesh_cfg.get("h", 1.0 / (int(mesh_cfg["nx"]) - 1)))
    boundaries = build_structured_stenosis_boundaries(
        nx=int(mesh_cfg["nx"]),
        ny=int(mesh_cfg["ny"]),
        lb=mesh_cfg["lb"],
        ub=mesh_cfg["ub"],
        R0=float(mesh_cfg["R0"]),
        severity=float(mesh_cfg["severity"]),
        x_center=float(mesh_cfg["x_center"]),
        half_width=float(mesh_cfg["half_width"]),
    )
    save_dir = output_dir / mesh_cfg.get("mesh_plot_name", "mesh.png")
    return HCubeMesh(
        *boundaries,
        h=h,
        plot_flag=bool(mesh_cfg.get("plot_mesh", False)),
        save_flag=bool(mesh_cfg.get("save_mesh", False)),
        save_dir=str(save_dir),
        tol_mesh=float(mesh_cfg.get("tol_mesh", 1e-8)),
        tol_joint=float(mesh_cfg.get("tol_joint", 1e-6)),
    )


def build_dataloader_from_config(config: dict, mesh: HCubeMesh) -> DataLoader:
    train_set = VaryGeoDatasetPairedSolution([mesh], solution_list=None)
    return DataLoader(dataset=train_set, batch_size=int(config["training"].get("batch_size", 1)))


class USCNNSep(nn.Module):
    def __init__(self, h, nx, ny, nVarIn, nVarOut, initWay, device, k=5, s=1, p=2):
        super(USCNNSep, self).__init__()
        self.initWay = initWay
        self.nVarIn = nVarIn
        self.nVarOut = nVarOut
        self.k = k
        self.s = 1
        self.p = 2
        self.deltaX = h
        self.nx = nx
        self.ny = ny
        W1 = 16
        W2 = 32
        self.relu = nn.ReLU()
        self.US = nn.Upsample(size=[self.ny - 2, self.nx - 2], mode="bicubic")
        self.conv1 = nn.Conv2d(self.nVarIn, W1, kernel_size=k, stride=s, padding=p)
        self.conv2 = nn.Conv2d(W1, W2, kernel_size=k, stride=s, padding=p)
        self.conv3 = nn.Conv2d(W2, W1, kernel_size=k, stride=s, padding=p)
        self.conv4 = nn.Conv2d(W1, self.nVarOut, kernel_size=k, stride=s, padding=p)
        self.pixel_shuffle1 = nn.PixelShuffle(1)
        self.conv11 = nn.Conv2d(self.nVarIn, W1, kernel_size=k, stride=s, padding=p)
        self.conv22 = nn.Conv2d(W1, W2, kernel_size=k, stride=s, padding=p)
        self.conv33 = nn.Conv2d(W2, W1, kernel_size=k, stride=s, padding=p)
        self.conv44 = nn.Conv2d(W1, self.nVarOut, kernel_size=k, stride=s, padding=p)
        self.pixel_shuffle11 = nn.PixelShuffle(1)
        self.conv111 = nn.Conv2d(self.nVarIn, W1, kernel_size=k, stride=s, padding=p)
        self.conv222 = nn.Conv2d(W1, W2, kernel_size=k, stride=s, padding=p)
        self.conv333 = nn.Conv2d(W2, W1, kernel_size=k, stride=s, padding=p)
        self.conv444 = nn.Conv2d(W1, self.nVarOut, kernel_size=k, stride=s, padding=p)
        self.pixel_shuffle111 = nn.PixelShuffle(1)
        if self.initWay is not None:
            self._initialize_weights()

        dxi_filter = torch.Tensor(
            [[[[0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0], [1.0, -8.0, 0.0, 8.0, -1.0], [0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]]]]
        ).to(device) / 12.0 / self.deltaX
        self.convdxi = nn.Conv2d(1, 1, (5, 5), stride=1, padding=0, bias=None)
        self.convdxi.weight = nn.Parameter(dxi_filter, requires_grad=False)

        deta_filter = torch.Tensor(
            [[[[0.0, 0.0, 1.0, 0.0, 0.0], [0.0, 0.0, -8.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 8.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0, 0.0]]]]
        ).to(device) / 12.0 / self.deltaX
        self.convdeta = nn.Conv2d(1, 1, (5, 5), stride=1, padding=0, bias=None)
        self.convdeta.weight = nn.Parameter(deta_filter, requires_grad=False)

        lap_filter = torch.Tensor(
            [[[[0.0, 0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 16.0, 0.0, 0.0], [-1.0, 16.0, -60.0, 16.0, -1.0], [0.0, 0.0, 16.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0, 0.0]]]]
        ).to(device) / 12.0 / self.deltaX / self.deltaX
        self.convlap = nn.Conv2d(1, 1, (5, 5), stride=1, padding=0, bias=None)
        self.convlap.weight = nn.Parameter(lap_filter, requires_grad=False)

    def forward(self, x):
        x = self.US(x)
        x1 = self.relu(self.conv1(x))
        x1 = self.relu(self.conv2(x1))
        x1 = self.relu(self.conv3(x1))
        x1 = self.pixel_shuffle1(self.conv4(x1))

        x2 = self.relu(self.conv11(x))
        x2 = self.relu(self.conv22(x2))
        x2 = self.relu(self.conv33(x2))
        x2 = self.pixel_shuffle11(self.conv44(x2))

        x3 = self.relu(self.conv111(x))
        x3 = self.relu(self.conv222(x3))
        x3 = self.relu(self.conv333(x3))
        x3 = self.pixel_shuffle111(self.conv444(x3))
        return torch.cat([x1, x2, x3], axis=1)

    def _initialize_weights(self):
        if self.initWay == "kaiming":
            init.kaiming_normal_(self.conv1.weight, mode="fan_out", nonlinearity="relu")
            init.kaiming_normal_(self.conv2.weight, mode="fan_out", nonlinearity="relu")
            init.kaiming_normal_(self.conv3.weight, mode="fan_out", nonlinearity="relu")
            init.kaiming_normal_(self.conv4.weight)
            init.kaiming_normal_(self.conv11.weight, mode="fan_out", nonlinearity="relu")
            init.kaiming_normal_(self.conv22.weight, mode="fan_out", nonlinearity="relu")
            init.kaiming_normal_(self.conv33.weight, mode="fan_out", nonlinearity="relu")
            init.kaiming_normal_(self.conv44.weight)
            init.kaiming_normal_(self.conv111.weight, mode="fan_out", nonlinearity="relu")
            init.kaiming_normal_(self.conv222.weight, mode="fan_out", nonlinearity="relu")
            init.kaiming_normal_(self.conv333.weight, mode="fan_out", nonlinearity="relu")
            init.kaiming_normal_(self.conv444.weight)
        elif self.initWay == "ortho":
            init.orthogonal_(self.conv1.weight, init.calculate_gain("relu"))
            init.orthogonal_(self.conv2.weight, init.calculate_gain("relu"))
            init.orthogonal_(self.conv3.weight, init.calculate_gain("relu"))
            init.orthogonal_(self.conv4.weight)
            init.orthogonal_(self.conv11.weight, init.calculate_gain("relu"))
            init.orthogonal_(self.conv22.weight, init.calculate_gain("relu"))
            init.orthogonal_(self.conv33.weight, init.calculate_gain("relu"))
            init.orthogonal_(self.conv44.weight)
            init.orthogonal_(self.conv111.weight, init.calculate_gain("relu"))
            init.orthogonal_(self.conv222.weight, init.calculate_gain("relu"))
            init.orthogonal_(self.conv333.weight, init.calculate_gain("relu"))
            init.orthogonal_(self.conv444.weight)
        else:
            raise ValueError("Only Kaiming or Orthogonal initializer can be used!")


def build_model_from_config(config: dict, device: torch.device) -> USCNNSep:
    mesh_cfg = config["mesh"]
    model_cfg = config["model"]
    h = float(mesh_cfg.get("h", 1.0 / (int(mesh_cfg["nx"]) - 1)))
    model = USCNNSep(
        h=h,
        nx=int(mesh_cfg["nx"]),
        ny=int(mesh_cfg["ny"]),
        nVarIn=int(model_cfg.get("n_var_input", 2)),
        nVarOut=int(model_cfg.get("n_var_output", 1)),
        initWay=model_cfg.get("init_way", "kaiming"),
        device=device,
        k=int(model_cfg.get("kernel_size", 5)),
        s=int(model_cfg.get("stride", 1)),
        p=int(model_cfg.get("padding", 2)),
    )
    return model.to(device)
