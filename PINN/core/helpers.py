import numpy as np
import torch
import yaml
import os
import random
import pandas as pd
from functools import lru_cache
from typing import Callable
from pathlib import Path
from typing import Any, Optional
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.tri as mtri


def save_animation(anim: FuncAnimation, out_path: str, fps: int = 5) -> None:
    """
    Save an animation and safely disconnect stale draw hooks before closing.
    This avoids backend-specific draw-event races on some Matplotlib builds.
    """
    anim.save(out_path, writer=PillowWriter(fps=fps))

    first_draw_id = getattr(anim, "_first_draw_id", None)
    if first_draw_id is not None:
        anim._fig.canvas.mpl_disconnect(first_draw_id)
        anim._first_draw_id = None

    plt.close(anim._fig)

# ------------------------- basic helpers ----------------------------------------------------------------
@lru_cache()
def load_config(path: str = "./configs.yaml") -> dict[str, Any]:
    cfg_path = Path(path).expanduser().resolve() 
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)

    # cuBLAS determinism (must be set before CUDA matmul is used)
    # best to set this at process start (top of main script) as well
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        # torch.set_num_threads(1)
        # torch.set_num_interop_threads(1)

        torch.use_deterministic_algorithms(True)

        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        # reduce cross-GPU drift from TF32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            torch.set_float32_matmul_precision("highest")
        except Exception:
            pass

class StenosisGeom:
    def __init__(
        self,
        lb: torch.Tensor,   # shape [3]
        ub: torch.Tensor,   # shape [3]
        severity: float,    # stenosis severity, percentage of total height
        x_center: float,    # stenosis center, percentage from total length
        width: float,       # stenosis width, percentage of total length
    ) -> None:
        self.lb = lb
        self.ub = ub

        self.R0 = ub[1] # assuming symmetry
        self.x_center = x_center * (ub[0] - lb[0]) + lb[0]
        self.severity = severity
        self.width = width * (ub[0] - lb[0])
        self.half_width = 0.5 * self.width

    def _profile(self, x: torch.Tensor) -> torch.Tensor:
        # 1 at center, 0 at |x-xc| = half_width, exactly 0 outside
        u = (x - self.x_center) / self.half_width
        inside = (u.abs() <= 1.0)
        prof_inside = 0.5 * (1.0 + torch.cos(torch.pi * u))
        return torch.where(inside, prof_inside, torch.zeros_like(x))

    def radius(self, x: torch.Tensor) -> torch.Tensor:
        return self.R0 * (1.0 - self.severity * self._profile(x))

    def _dRdx(self, x: torch.Tensor) -> torch.Tensor:
        u = (x - self.x_center) / self.half_width
        inside = (u.abs() <= 1.0)
        dR_inside = (
            self.R0
            * self.severity
            * (torch.pi / (2.0 * self.half_width))
            * torch.sin(torch.pi * u)
        )
        return torch.where(inside, dR_inside, torch.zeros_like(x))

    def wall_normal_top(self, x: torch.Tensor) -> torch.Tensor:
        dR = self._dRdx(x)
        tx = torch.ones_like(dR)
        ty = dR
        t = torch.cat([tx, ty], dim=1)
        t = t / (t.norm(dim=1, keepdim=True) + 1e-12)

        n_x = -t[:, 1:2]
        n_y = t[:, 0:1]
        return torch.cat([n_x, n_y], dim=1)

    def wall_normal_bottom(self, x: torch.Tensor) -> torch.Tensor:
        dR = self._dRdx(x)
        tx = torch.ones_like(dR)
        ty = -dR
        t = torch.cat([tx, ty], dim=1)
        t = t / (t.norm(dim=1, keepdim=True) + 1e-12)

        n_x = t[:, 1:2]
        n_y = -t[:, 0:1]
        return torch.cat([n_x, n_y], dim=1)

    def to_dict(self) -> dict[str, Callable]:
        # Keeps compatibility with old make_stenosis_geom return shape
        return {
            "radius": self.radius,
            "R0": float(self.R0),
            "normal_top": self.wall_normal_top,
            "normal_bottom": self.wall_normal_bottom,
        }


def make_stenosis_geom(
    lb: torch.Tensor,# shape [3]
    ub: torch.Tensor,# shape [3]
    severity: float, # stenosis severity, persentage of total height
    x_center: float, # stenosis center, percentage from total length
    width: float,    # stenosis width, percentage of total length
) -> dict[str, Callable]:
    """       
    given local x (a slice on x or interval)
    it finds the distance from the global center (defined in make_stenosis_geom)
    for each x point, it returns the discounted R0=H/2 which is the y.top at x
    given that this is the stenosis vessel (with defined severity and width parameters)
    """

    geom = StenosisGeom(lb, ub, severity, x_center, width)
    return geom.to_dict()

def masks(
        xf: torch.Tensor,  # of shape (Nx*Ny*Nt, 1)
        yf: torch.Tensor,  # of shape (Nx*Ny*Nt, 1) 
        tf: torch.Tensor,  # of shape (Nx*Ny*Nt, 1)
        *, 
        lb: torch.Tensor,  # of shape (3)
        ub: torch.Tensor,  # of shape (3)
        radius_fn: Callable
        ):

    eps = 1e-6
    ic_mask = (tf <= lb[2] + eps) & (tf >= lb[2] - eps)
    inlet_mask = (xf <= lb[0] + eps) & (xf >= lb[0] - eps) & ~ic_mask
    outlet_mask = (xf >= ub[0] - eps) & (xf <= ub[0] + eps) & ~ic_mask

    r = radius_fn(xf)
    top_wall_mask = (yf >= r - eps) & (yf <= r + eps) & ~ic_mask
    bottom_wall_mask = (yf >= -r - eps) & (yf <= -r + eps) & ~ic_mask
    wall_mask = top_wall_mask | bottom_wall_mask

    interior_mask = ~(ic_mask | inlet_mask | outlet_mask | wall_mask)
    return ic_mask, inlet_mask, outlet_mask, top_wall_mask, bottom_wall_mask, interior_mask


def mesh(x: torch.Tensor, y: torch.Tensor, t: torch.Tensor, device):
    """
    input: x, y, t - 1D tensors with Nx, Ny, Nt elements respectively.
    output: x, y, t - 2D tensors with shape (Nx*Ny*Nt, 1) = (N, 1)
    aka x = [ [x1] ,  [x2], ..., [xN] ]  
    """
    x, y, t = torch.meshgrid(x, y, t, indexing="ij")
    xmeshed = x.reshape(-1, 1).to(device)
    ymeshed = y.reshape(-1, 1).to(device)
    tmeshed = t.reshape(-1, 1).to(device)

    return xmeshed, ymeshed, tmeshed

# ------------------------- helpers for model.py ----------------------------------------------------------
def gradients(
        y: torch.Tensor,
        x: torch.Tensor,
):
    return torch.autograd.grad(
        outputs = y,
        inputs = x,
        grad_outputs = torch.ones_like(y),
        retain_graph = True,
        create_graph = True,
    )[0]

def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------- helpers for train.py and for diagnosis.py ----------------------------------------------

def simple_ic_u_v(x, y):
    u = torch.zeros_like(y)
    v = torch.zeros_like(u)
    return u, v

def inlet_bc_u_v(x, # shape (N, 1) 
                 y, # shape (N, 1) 
                 radius_fn, 
                 U_max):

    # having values of local x = 0
    # it returns values of u at all (0, y)
    # having y values calculated from radius_fn

    R = radius_fn(x)
    y_over_R = y / (R + 1e-8)
    u = U_max * (1.0 - y_over_R**2)
    u = torch.clamp(u, min=0.0) # ensure that there is no negative velocity
    v = torch.zeros_like(u)

    return u, v

def outlet_bc_p(x):
    return torch.zeros_like(x)

def wall_bc_u_v(x):
    u = torch.zeros_like(x)
    v = torch.zeros_like(x)

    return u, v

def plot_losses(
        total_phys_losses: np.ndarray, 
        bc_losses: np.ndarray, 
        ic_losses: np.ndarray, 
        momentum_losses: np.ndarray, 
        data_losses: Optional[np.ndarray] = None
        ):
    
    plt.plot([i for i in range(len(bc_losses))], bc_losses, label = "BC Losses")
    plt.plot([i for i in range(len(ic_losses))], ic_losses, label = "IC Losses")
    plt.plot([i for i in range(len(momentum_losses))], momentum_losses, label = "Momentum Equation Losses")
    plt.plot([i for i in range(len(total_phys_losses))], total_phys_losses, label = "Total Weighted Physics Losses")

    plt.legend()

    plt.title("Loss History Plot")
    plt.xlabel("Iterations")
    plt.ylabel("Total Loss")
    plt.grid()
    plt.tight_layout()

    plt.savefig("./prediction/losses", bbox_inches='tight')
    plt.close()
    plt.show()


def plot_losses_and_terms(losses: tuple, terms: tuple):
    pass

def plot_losses_stacked(
        losses: tuple,    # consists of total_physics_loss, bc_losses, ic_losses, momentum_losses 
        terms: tuple,
        itt: int          # from which interation to show residuals
        ,steady: bool = False
        ):
    
    total_phys_losses = losses[0]
    bc_losses = losses[1]

    if not steady:
       ic_losses = losses[2]
    
    momentum_losses = losses[-1]

    i=0
    if not steady:
        u_t = terms[0]
        v_t = terms[1]
        i += 1
    conv_u = terms[i]
    conv_v = terms[i+1]
    p_x = terms[i+2]
    p_y = terms[i+3]
    lap_u = terms[i+4]
    lap_v = terms[i+5]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10))
    
    # --- First plot ---
    ax1.plot(range(len(bc_losses) - itt), bc_losses[itt : ], label="BC Losses")
    
    if not steady:
        ax1.plot(range(len(ic_losses) - itt), ic_losses[itt : ], label="IC Losses")
    ax1.plot(range(len(momentum_losses) - itt), momentum_losses[itt : ], label="Momentum Equation Losses")
    ax1.plot(range(len(total_phys_losses) - itt), total_phys_losses[itt : ], label="Total Weighted Physics Losses")
    
    # if data_losses is not None:
    #     ax1.plot(range(len(data_losses)), data_losses, label="Data Losses")
    
    ax1.set_title("Loss History Plot")
    ax1.set_ylabel("Loss Value")
    ax1.grid(True)
    ax1.legend()
    
    # --- Second plot ---

    if not steady:
        ax2.plot(range(len(u_t) - itt), u_t[itt : ], label="du/dt")
        ax2.plot(range(len(v_t) - itt), v_t[itt : ], label="dv/dt")
    ax2.plot(range(len(conv_u) - itt), conv_u[itt : ], label="du/dx + du/dy")
    ax2.plot(range(len(conv_v) - itt), conv_v[itt : ], label="dv/dx + dv/dy")
    ax2.plot(range(len(p_x) - itt), p_x[itt : ], label="dp/dx")
    ax2.plot(range(len(p_y) - itt), p_y[itt : ], label="dp/dy")
    ax2.plot(range(len(lap_u) - itt), lap_u[itt : ], label="lap_u")
    ax2.plot(range(len(lap_v) - itt), lap_v[itt : ], label="lap_v")
    
    ax2.set_title("Momentum Equation Terms")
    ax2.set_xlabel("Iterations")
    ax2.set_ylabel("Value")
    ax2.grid(True)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig("./data/training data/losses_stacked", bbox_inches='tight', dpi=600)
    plt.show()
    plt.close(fig)

# ------------------------------- helpers for diagnosis.py or main.py -----------------------------------------

def _match_scatter_xy(x, y):
    x = np.asarray(x).reshape(-1)
    y = np.asarray(y).reshape(-1)

    if x.size == 1 and y.size > 1:
        x = np.full(y.shape, x.item(), dtype=x.dtype)
    elif y.size == 1 and x.size > 1:
        y = np.full(x.shape, y.item(), dtype=y.dtype)
    elif x.size != y.size:
        raise ValueError(f"scatter needs same size: x={x.size}, y={y.size}")

    return x, y

def save_sample_points_plot(
    x_f, y_f, x_ic, y_ic, x_in, y_in, x_out, y_out,
    x_wall, y_wall, lb, ub, itt, radius_fn, dpi=300

):


    def to_np(a):
        if isinstance(a, torch.Tensor):
            return a.detach().cpu().numpy()
        return np.asarray(a)

    lbx, _, _ = lb
    ubx, _, _ = ub

    x_f = to_np(x_f); y_f = to_np(y_f)
    x_ic = to_np(x_ic); y_ic = to_np(y_ic)
    x_in = to_np(x_in); y_in = to_np(y_in)
    x_out = to_np(x_out); y_out = to_np(y_out)
    x_wall = to_np(x_wall); y_wall = to_np(y_wall)

    x_wall_plot = np.linspace(lbx, ubx, 400, dtype=np.float32)
    with torch.no_grad():
        r_wall_plot = radius_fn(torch.tensor(x_wall_plot).reshape(-1, 1)).cpu().numpy().reshape(-1)

    fig, ax = plt.subplots(figsize=(16, 8))

    ax.plot(x_wall_plot,  r_wall_plot, "k-", lw=1.5, alpha=0.7)
    ax.plot(x_wall_plot, -r_wall_plot, "k-", lw=1.5, alpha=0.7, label="Vessel wall")

    s_int = 0.5
    ax.scatter(x_f, y_f, s=s_int, alpha=0.4, label="Interior")
    if x_ic is not None:
        ax.scatter(x_ic, y_ic, s=s_int * 2, alpha=0.8, marker="s", label="IC (t0)")
    x_in_s, y_in_s = _match_scatter_xy(x_in, y_in)
    ax.scatter(x_in_s, y_in_s, s=s_int * 2, alpha=0.8, marker="^", label="Inlet")
    x_out_s, y_out_s = _match_scatter_xy(x_out, y_out)
    ax.scatter(x_out_s, y_out_s, s=s_int * 2, alpha=0.8, marker="v", label="Outlet")
    ax.scatter(x_wall, y_wall, s=s_int * 2, alpha=0.8, marker="*", label="Wall pts")

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Evaluation points")
    ax.grid(True, alpha=0.2, ls="--", lw=0.5)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper right", fontsize=9, markerscale=4, framealpha=0.9)

    plt.tight_layout()
    save_path = f"./data/training data/sample_points_{itt}.png"
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved sample points plot to {save_path}")


# --------------------------------- main.py helpers --------------------------------------------------------------
def generate_eval_points(lb, ub, nx: int, ny: int, nt: int, device: torch.device):
    x_vec = torch.linspace(lb[0], ub[0], nx, device=device, requires_grad=True)
    y_vec = torch.linspace(lb[1], ub[1], ny, device=device, requires_grad=True)
    t_vec = torch.linspace(lb[2], ub[2], nt, device=device, requires_grad=True)
    return x_vec, y_vec, t_vec


def save_inputs_to_npz(
    x_vec: torch.Tensor,
    y_vec: torch.Tensor,
    t_vec: torch.Tensor,
    path: str = "./data/eval data/",
    filename: str = "eval_points.npz",
) -> str:
    out_dir = Path(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid_path = str(out_dir / filename)

    np.savez_compressed(
        grid_path,
        x=x_vec.detach().cpu().numpy(),
        y=y_vec.detach().cpu().numpy(),
        t=t_vec.detach().cpu().numpy(),
    )
    return grid_path


def plot_2Dgrid(
    x_vec,
    y_vec,
    t_vec,
    t_index: int = 0,
    stride: int = 1,
    path: str = "./data/eval data/",
    filename: str = "eval_points.png",
):
    """
    Scatter plot of the (x,y) grid (time shown only in title).
    stride: plot every `stride`-th point to reduce plot density (1 = plot all)
    """
    # accept torch or numpy
    if torch.is_tensor(x_vec):
        x_np = x_vec.detach().cpu().numpy()
        y_np = y_vec.detach().cpu().numpy()
        t_np = t_vec.detach().cpu().numpy()
    else:
        x_np = np.asarray(x_vec)
        y_np = np.asarray(y_vec)
        t_np = np.asarray(t_vec)

    if not (0 <= t_index < len(t_np)):
        raise IndexError("t_index out of range")

    t_val = float(t_np[t_index])

    X, Y = np.meshgrid(x_np, y_np, indexing="ij")
    xs = X.ravel()[::stride]
    ys = Y.ravel()[::stride]

    out_dir = Path(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = str(out_dir / filename)

    plt.figure()
    plt.scatter(xs, ys, s=0.5)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"Grid points in (x,y) plane (t[{t_index}] = {t_val:.6g})")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_field_png_slice(
    prediction: dict,
    field_key: str,      # "U" or "V" or "P"
    time_index: int,
    out_png: str,
    title: Optional[str] = None,
    vmin=None,
    vmax=None,
):
    x = np.asarray(prediction["x"])
    y = np.asarray(prediction["y"])
    t = np.asarray(prediction["t"])
    F = np.asarray(prediction[field_key])  # (Nx, Ny, Nt)

    time_index = int(np.clip(time_index, 0, F.shape[2] - 1))
    t_val = float(t[time_index])
    img = F[:, :, time_index].T  # -> (Ny, Nx) for imshow

    out_png = str(out_png)
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)

    plt.figure()
    im = plt.imshow(
        img,
        origin="lower",
        extent=[x.min(), x.max(), y.min(), y.max()],
        aspect="auto",
        vmin=vmin,
        vmax=vmax,
    )
    plt.colorbar(im)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(title or f"{field_key} at t={t_val:.6g} (idx={time_index})")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()

def save_prediction_animation(predictions_all: dict):
    x = predictions_all["x"]  # shape (Nx, Ny, Nt)
    y = predictions_all["y"]  # shape (Nx, Ny, Nt)
    t = predictions_all["t"]  # shape (Nx, Ny, Nt)
    u = predictions_all["U"]  # shape (Nx, Ny, Nt)
    v = predictions_all["V"]  # shape (Nx, Ny, Nt)
    p = predictions_all["P"]  # shape (Nx, Ny, Nt)

    Nt = t[0, 0, :].shape[0]

    # Global color limits to avoid flickering
    u_min, u_max = u.min(), u.max()
    v_min, v_max = v.min(), v.max()
    p_min, p_max = p.min(), p.max()

    extent = [x.min(), x.max(), y.min(), y.max()]  # for imshow

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    ax_u, ax_v, ax_p = axes

    # init images (transpose so x is horizontal, y vertical)
    im_u = ax_u.imshow(
        u[:, :, 0].T,
        extent=extent,
        origin="lower",
        aspect="equal",
        vmin=u_min,
        vmax=u_max,
    )
    ax_u.set_title(r"$u(x,y,t)$")
    ax_u.set_xlabel("x")
    ax_u.set_ylabel("y")
    fig.colorbar(im_u, ax=ax_u, fraction=0.046, pad=0.04)

    im_v = ax_v.imshow(
        v[:, :, 0].T,
        extent=extent,
        origin="lower",
        aspect="equal",
        vmin=v_min,
        vmax=v_max,
    )
    ax_v.set_title(r"$v(x,y,t)$")
    ax_v.set_xlabel("x")
    ax_v.set_ylabel("y")
    fig.colorbar(im_v, ax=ax_v, fraction=0.046, pad=0.04)

    im_p = ax_p.imshow(
        p[:, :, 0].T,
        extent=extent,
        origin="lower",
        aspect="equal",
        vmin=p_min,
        vmax=p_max,
    )
    ax_p.set_title(r"$p(x,y,t)$")
    ax_p.set_xlabel("x")
    ax_p.set_ylabel("y")
    fig.colorbar(im_p, ax=ax_p, fraction=0.046, pad=0.04)

    plt.tight_layout()


    def update(frame_idx):
        im_u.set_array(u[:, :, frame_idx].T)
        im_v.set_array(v[:, :, frame_idx].T)
        im_p.set_array(p[:, :, frame_idx].T)

        t_val = float(t[0, 0, frame_idx])
        ax_u.set_title(rf"$u(x,y,t),\ t={t_val:.3f}$")
        ax_v.set_title(rf"$v(x,y,t),\ t={t_val:.3f}$")
        ax_p.set_title(rf"$p(x,y,t),\ t={t_val:.3f}$")

        return [im_u, im_v, im_p]

    anim = FuncAnimation(
        fig,
        update,
        frames=Nt,
        interval=200,   # ms between frames
        blit=True,
    )

    # Use PillowWriter -> save as GIF (no ffmpeg needed)
    save_animation(anim, "./prediction/pinn_flow_uvp.gif", fps=5)
    print("Animation saved to ./prediction/pinn_flow_uvp.gif")

# -------------------------- unused losses plot -------------------------------------------------


def plot_losses(
        total_phys_losses: np.ndarray, 
        bc_losses: np.ndarray, 
        ic_losses: np.ndarray, 
        momentum_losses: np.ndarray, 
        data_losses: Optional[np.ndarray] = None
        ):
    
    plt.plot([i for i in range(len(bc_losses))], bc_losses, label = "BC Losses")
    plt.plot([i for i in range(len(ic_losses))], ic_losses, label = "IC Losses")
    plt.plot([i for i in range(len(momentum_losses))], momentum_losses, label = "Momentum Equation Losses")
    plt.plot([i for i in range(len(total_phys_losses))], total_phys_losses, label = "Total Weighted Physics Losses")

    plt.legend()

    plt.title("Loss History Plot")
    plt.xlabel("Iterations")
    plt.ylabel("Total Loss")
    plt.grid()
    plt.tight_layout()

    plt.savefig("./prediction/losses", bbox_inches='tight')
    plt.close()
    plt.show()


def plot_losses_and_terms(losses: tuple, terms: tuple):
    pass

def plot_losses_stacked(
        losses: tuple,    # consists of total_physics_loss, bc_losses, ic_losses, momentum_losses 
        terms: tuple,
        itt: int          # from which interation to show residuals
        ,steady: bool = False
        ):
    
    total_phys_losses = losses[0]
    bc_losses = losses[1]

    if not steady:
       ic_losses = losses[2]
    
    momentum_losses = losses[-1]

    i=0
    if not steady:
        u_t = terms[0]
        v_t = terms[1]
        i += 1
    conv_u = terms[i]
    conv_v = terms[i+1]
    p_x = terms[i+2]
    p_y = terms[i+3]
    lap_u = terms[i+4]
    lap_v = terms[i+5]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10))
    
    # --- First plot ---
    ax1.plot(range(len(bc_losses) - itt), bc_losses[itt : ], label="BC Losses")
    
    if not steady:
        ax1.plot(range(len(ic_losses) - itt), ic_losses[itt : ], label="IC Losses")
    ax1.plot(range(len(momentum_losses) - itt), momentum_losses[itt : ], label="Momentum Equation Losses")
    ax1.plot(range(len(total_phys_losses) - itt), total_phys_losses[itt : ], label="Total Weighted Physics Losses")
    
    # if data_losses is not None:
    #     ax1.plot(range(len(data_losses)), data_losses, label="Data Losses")
    
    ax1.set_title("Loss History Plot")
    ax1.set_ylabel("Loss Value")
    ax1.grid(True)
    ax1.legend()
    
    # --- Second plot ---

    if not steady:
        ax2.plot(range(len(u_t) - itt), u_t[itt : ], label="du/dt")
        ax2.plot(range(len(v_t) - itt), v_t[itt : ], label="dv/dt")
    ax2.plot(range(len(conv_u) - itt), conv_u[itt : ], label="du/dx + du/dy")
    ax2.plot(range(len(conv_v) - itt), conv_v[itt : ], label="dv/dx + dv/dy")
    ax2.plot(range(len(p_x) - itt), p_x[itt : ], label="dp/dx")
    ax2.plot(range(len(p_y) - itt), p_y[itt : ], label="dp/dy")
    ax2.plot(range(len(lap_u) - itt), lap_u[itt : ], label="lap_u")
    ax2.plot(range(len(lap_v) - itt), lap_v[itt : ], label="lap_v")
    
    ax2.set_title("Momentum Equation Terms")
    ax2.set_xlabel("Iterations")
    ax2.set_ylabel("Value")
    ax2.grid(True)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig("./data/training data/losses_stacked", bbox_inches='tight', dpi=600)
    plt.show()
    plt.close(fig)