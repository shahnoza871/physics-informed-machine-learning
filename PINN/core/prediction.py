import torch
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.animation import FuncAnimation, PillowWriter

from core.helpers import load_config, save_animation
from core.data_sampling import read_sample

# ----------------------------- utilities -------------------------------------------------------------



def _ordered_unique(vals: np.ndarray) -> np.ndarray:
    vals = np.asarray(vals).reshape(-1)
    uniq, first_idx = np.unique(vals, return_index=True)
    order = np.argsort(first_idx)
    return uniq[order]


def to_space_time_from_flat(
    x_flat: np.ndarray,
    y_flat: np.ndarray,
    t_flat: np.ndarray,
    field_flat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert flattened (x, y, t, field) samples into:
      x_space: (n_space,)
      y_space: (n_space,)
      t_vals:  (nt,)
      field:   (n_space, nt)
    by grouping rows per time and aligning each slice by lexicographic (x, y) order.
    """
    x_flat = np.asarray(x_flat).reshape(-1)
    y_flat = np.asarray(y_flat).reshape(-1)
    t_flat = np.asarray(t_flat).reshape(-1)

    field_flat = np.asarray(field_flat).reshape(-1)
    if not (x_flat.size == y_flat.size == t_flat.size == field_flat.size):
        raise ValueError("x, y, t, and field must have identical flattened lengths")
    t_vals = _ordered_unique(t_flat)
    if t_vals.size == 0:
        raise ValueError("No time values found for unstructured animation")
    idx0 = np.where(np.isclose(t_flat, t_vals[0], rtol=1e-9, atol=1e-12))[0]
    if idx0.size == 0:
        raise ValueError("Could not find rows for initial time slice")
    x0 = x_flat[idx0]
    y0 = y_flat[idx0]
    ord0 = np.lexsort((y0, x0))
    x_space = x0[ord0]
    y_space = y0[ord0]
    n_space = x_space.size
    nt = t_vals.size
    field_st = np.empty((n_space, nt), dtype=field_flat.dtype)
    for k, tk in enumerate(t_vals):
        idxk = np.where(np.isclose(t_flat, tk, rtol=1e-9, atol=1e-12))[0]
        if idxk.size != n_space:
            raise ValueError(
                f"Inconsistent number of spatial points at t={tk}: "
                f"{idxk.size} vs expected {n_space}"
            )
        xk = x_flat[idxk]
        yk = y_flat[idxk]
        ordk = np.lexsort((yk, xk))
        xk = xk[ordk]
        yk = yk[ordk]
        if not (np.allclose(xk, x_space) and np.allclose(yk, y_space)):
            raise ValueError(
                "Spatial point set/order varies across time slices; "
                "cannot build a consistent (n_space, nt) field directly."
            )
        field_st[:, k] = field_flat[idxk][ordk]
    return x_space, y_space, t_vals, field_st

# import pandas as pd
# exp = "experiment_2"
# filename=f"tube_wout_s_par"
# tTerminal = 10
# dt = 0.5

# ----------------------------- loading data ----------------------------------------------------------

def read_benchmark(exp: str, filename: str, tTerminal: float, dt: float) -> dict[str, np.ndarray]:

    t = [0.0 + i*dt for i in range(int(tTerminal/dt) + 1)]
    t = t[1:]

    benchmark = pd.DataFrame()

    for i in range(len(t)):
        time  = f"{t[i]}"[:-2] if t[i].is_integer() else t[i]
        data = pd.read_csv(f"../../{exp}/{filename}_{time}_s.csv")
        data["t"] = t[i]
        benchmark = pd.concat([benchmark, data], ignore_index=True)

    return {
        "x": benchmark["x"].to_numpy(),
        "y": benchmark["y"].to_numpy(),
        "t": benchmark["t"].to_numpy(),
        "spacial unit": "m",
        "u": benchmark["u_v"].to_numpy(),
        "v": benchmark["v_v"].to_numpy(),
        "p": benchmark["pressure"].to_numpy(),
    }

def snapshot_unstructured_mesh(x, y, t, spacial_unit, u, v, p) -> None:

        x_vec, y_vec, t_vec, u_vec = to_space_time_from_flat(x, y, t, u)
        _, _, _, v_vec = to_space_time_from_flat(x, y, t, v)
        _, _, _, p_vec = to_space_time_from_flat(x, y, t, p)  

        mid_t_idx = len(t_vec) // 2

        U_init = u_vec[:, 0]
        V_init = v_vec[:, 0]
        P_init = p_vec[:, 0]

        U_mid = u_vec[:, mid_t_idx]
        V_mid = v_vec[:, mid_t_idx]
        P_mid = p_vec[:, mid_t_idx]

        U_last = u_vec[:, -1]
        V_last = v_vec[:, -1]
        P_last = p_vec[:, -1]

        return {
            "x": x_vec,
            "y": y_vec,
            "t_init": float(t_vec.min().item()),
            "spacial unit": spacial_unit,
            "t_mid": float(t_vec[mid_t_idx].item()),
            "t_last": float(t_vec.max().item()),
            "U_init": U_init,
            "V_init": V_init,
            "P_init": P_init,
            "U_mid": U_mid,
            "V_mid": V_mid,
            "P_mid": P_mid,
            "U_last": U_last,
            "V_last": V_last,
            "P_last": P_last,
        }


def load_prediction_dict(trainer, 
                         device: torch.device, 
                         benchmark_data: dict = None) -> dict:

    trainer.model.to(device)
    trainer.model.eval()

    lb = trainer.model.lb.squeeze(0)
    ub = trainer.model.ub.squeeze(0)

    if benchmark_data is not None:
        x_vec = torch.tensor(benchmark_data["x"], device=device, dtype=trainer.dtype)
        y_vec = torch.tensor(benchmark_data["y"], device=device, dtype=trainer.dtype)
        t_vec = torch.tensor(benchmark_data["t"], device=device, dtype=trainer.dtype)

    else:
        x_vec = torch.linspace(lb[0], ub[0], 128)  
        y_vec = torch.linspace(lb[1], ub[1], 64)   
        t_vec = torch.linspace(lb[2], ub[2], 16) 

    lam1 = getattr(trainer.model, "lambda_1", 0.01)
    lam2 = getattr(trainer.model, "lambda_2", 1.0)
    if isinstance(lam1, torch.Tensor):
        lam1 = float(lam1.detach().cpu().item())
    if isinstance(lam2, torch.Tensor):
        lam2 = float(lam2.detach().cpu().item())

    if benchmark_data is not None:
        _, u_pred, v_pred, p_pred = trainer.predict(x_vec, y_vec, t_vec, meshed=True)

        snapshots = snapshot_unstructured_mesh(x_vec, y_vec, t_vec, 
                                               trainer.model.spacial_unit,
                                               u_pred.detach().reshape(-1), 
                                               v_pred.detach().reshape(-1), 
                                               p_pred.detach().reshape(-1))

        snapshots["lambda_1"] = lam1
        snapshots["lambda_2"] = lam2
        
    else:
        _, u_pred, v_pred, p_pred = trainer.predict(x_vec, y_vec, t_vec, meshed=False)

        x_vec = x_vec.detach().cpu().numpy()
        y_vec = y_vec.detach().cpu().numpy()

        t_vec = t_vec.view(-1)
        mid_t_idx = len(t_vec)//2

        u_pred = u_pred.reshape(128, 64, 16)
        v_pred = v_pred.reshape(128, 64, 16)
        p_pred = p_pred.reshape(128, 64, 16)

        U_init = u_pred[:, :, 0].detach().cpu().numpy()
        V_init = v_pred[:, :, 0].detach().cpu().numpy()
        P_init = p_pred[:, :, 0].detach().cpu().numpy()

        U_mid = u_pred[:, :, mid_t_idx].detach().cpu().numpy()
        V_mid = v_pred[:, :, mid_t_idx].detach().cpu().numpy()
        P_mid = p_pred[:, :, mid_t_idx].detach().cpu().numpy()

        U_last = u_pred[:, :, -1].detach().cpu().numpy()
        V_last = v_pred[:, :, -1].detach().cpu().numpy()
        P_last = p_pred[:, :, -1].detach().cpu().numpy()

        t_init = float(t_vec.min().item())
        t_mid = float(t_vec[mid_t_idx].item())
        t_last = float(t_vec.max().item())

        snapshots = {
            "x": x_vec,
            "y": y_vec,

            "spacial unit": trainer.model.spacial_unit,

            "U_init": U_init, # at initial t, aka t = lb[2]
            "V_init": V_init,
            "P_init": P_init,

            "U_mid": U_mid, # at mid t, aka t ~ ub[2]/2
            "V_mid": V_mid,
            "P_mid": P_mid,

            "U_last": U_last, # at final t, aka t = ub[2]
            "V_last": V_last,
            "P_last": P_last,

            "lambda_1": lam1,
            "lambda_2": lam2,
            "t_init": t_init, # = lb[2]
            "t_mid": t_mid, # ~ ub[2]/2
            "t_last": t_last, # = ub[2]
        }

    return snapshots

def load_all_predictions(trainer, 
                         device: torch.device, 
                         benchmark_data: dict = None) -> dict[str, np.ndarray]:

    config = load_config()

    trainer.model.to(device)
    trainer.model.eval()

    if benchmark_data is not None:

        x_vec = benchmark_data["x"]
        y_vec = benchmark_data["y"]
        t_vec = benchmark_data["t"]
    else:
        nx = config.get("sampling").get("eval_nx")
        ny = config.get("sampling").get("eval_ny")
        nt = config.get("sampling").get("eval_nt")

        x_vec, y_vec, t_vec = read_sample(exp=trainer.config.get("experiment"))

    x = torch.tensor(x_vec, device=device, dtype=trainer.dtype)
    y = torch.tensor(y_vec, device=device, dtype=trainer.dtype)
    t = torch.tensor(t_vec, device=device, dtype=trainer.dtype)

    # print("X SHAPE IS ", x.shape)
    _, u_pred, v_pred, p_pred = trainer.predict(x, y, t, meshed=True)


    if benchmark_data is not None:
        predictions = {
            "x": x.detach().cpu().numpy(),  # shape (N,)
            "y": y.detach().cpu().numpy(),  # shape (N,)
            "t": t.detach().cpu().numpy(),  # shape (N,)
            "spacial unit": trainer.model.spacial_unit,
            "u": u_pred.reshape(-1).detach().cpu().numpy(), # shape (N,)
            "v": v_pred.reshape(-1).detach().cpu().numpy(), # shape (N,)
            "p": p_pred.reshape(-1).detach().cpu().numpy() # shape (N,)
        }
    
    else:
        expected_points = nx * ny * nt
        if x.numel() != expected_points or y.numel() != expected_points or t.numel() != expected_points:
            raise ValueError(
                f"Unexpected eval sample size: got {(x.numel(), y.numel(), t.numel())}, "
                f"expected {(expected_points, expected_points, expected_points)} "
                f"from (nx, ny, nt)=({nx}, {ny}, {nt})"
            )
        x_grid = x.reshape(nx, ny, nt)
        y_grid = y.reshape(nx, ny, nt)
        t_grid = t.reshape(nx, ny, nt)

        predictions = {
            "x": x_grid[:, 0, 0].detach().cpu().numpy(),  # shape (nx,)
            "y": y_grid[0, :, 0].detach().cpu().numpy(),  # shape (ny,)
            "t": t_grid[0, 0, :].detach().cpu().numpy(),  # shape (nt,)
            "spacial unit": trainer.model.spacial_unit,
            "u": u_pred.reshape(nx, ny, nt).detach().cpu().numpy(), # shape (nx, ny, nt)
            "v": v_pred.reshape(nx, ny, nt).detach().cpu().numpy(), # shape (nx, ny, nt)
            "p": p_pred.reshape(nx, ny, nt).detach().cpu().numpy() # shape (nx, ny, nt)
        }

    # print("PREDICTION TYPES: ", type(predictions["x"]), type(predictions["y"]), type(predictions["t"]), type(predictions["u"]), type(predictions["v"]), type(predictions["p"]))

    return predictions

def load_steady_predictions(trainer_path):
    config = load_config()
    if not config.get("steady"):
        raise ValueError("load_steady_predictions() is intended for config['steady'] == True")

    from core.train import TrainerSteady

    torch.set_default_dtype(getattr(torch, str(config.get("ftype")).split(".")[-1]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # trainer_path = "./prediction/pinn.pth" if not config.get("test_run") else "./prediction/pinn_test_run.pth"
    checkpoints = torch.load(trainer_path, map_location=device)
    geom_params = checkpoints["geom_params"]

    trainer = TrainerSteady(geom_params=geom_params, config=config)
    trainer.model.load_state_dict(checkpoints["state_dict"])
    trainer.model.to(device)
    trainer.model.eval()

    lb = trainer.model.lb.squeeze(0)
    ub = trainer.model.ub.squeeze(0)
    spacial_unit = trainer.model.spacial_unit
    # lb = checkpoints["lb"].squeeze(0)
    # ub = checkpoints["ub"].squeeze(0)
    nx = int(config.get("sampling").get("eval_nx"))
    ny = int(config.get("sampling").get("eval_ny"))

    x_vec = torch.linspace(lb[0], ub[0], nx, device=device, dtype=trainer.dtype)
    y_vec = torch.linspace(lb[1], ub[1], ny, device=device, dtype=trainer.dtype)
    t_dummy = torch.zeros(1, device=device, dtype=trainer.dtype)

    _, u_pred, v_pred, p_pred = trainer.predict(x_vec, y_vec, t_dummy, meshed=False)

    u = u_pred.reshape(nx, ny).detach().cpu().numpy()
    v = v_pred.reshape(nx, ny).detach().cpu().numpy()
    p = p_pred.reshape(nx, ny).detach().cpu().numpy()
    speed = np.hypot(u, v)

    x = x_vec.detach().cpu().numpy()
    y = y_vec.detach().cpu().numpy()
    X, Y = np.meshgrid(x, y, indexing="ij")

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    ax_u, ax_v, ax_p, ax_s = axes

    cs1 = ax_u.contourf(X, Y, u, levels=50)
    fig.colorbar(cs1, ax=ax_u, fraction=0.046, pad=0.04)
    ax_u.set_title(r"$u(x,y)$" + f" [{spacial_unit}/s]")
    ax_u.set_xlabel(f"x, [{spacial_unit}]")
    ax_u.set_ylabel(f"y, [{spacial_unit}]")
    ax_u.axis("equal")

    cs2 = ax_v.contourf(X, Y, v, levels=50)
    fig.colorbar(cs2, ax=ax_v, fraction=0.046, pad=0.04)
    ax_v.set_title(r"$v(x,y)$" + f" [{spacial_unit}/s]")
    ax_v.set_xlabel(f"x, [{spacial_unit}]")
    ax_v.set_ylabel(f"y, [{spacial_unit}]")
    ax_v.axis("equal")

    cs3 = ax_p.contourf(X, Y, p, levels=50)
    fig.colorbar(cs3, ax=ax_p, fraction=0.046, pad=0.04)
    ax_p.set_title(r"$p(x,y)$" + f" [N/{spacial_unit}2]")
    ax_p.set_xlabel(f"x, [{spacial_unit}]")
    ax_p.set_ylabel(f"y, [{spacial_unit}]")
    ax_p.axis("equal")

    cs4 = ax_s.contourf(X, Y, speed, levels=50)
    fig.colorbar(cs4, ax=ax_s, fraction=0.046, pad=0.04)
    ax_s.set_title(r"$|U|(x,y)$" + f" [{spacial_unit}/s]")
    ax_s.set_xlabel(f"x, [{spacial_unit}]")
    ax_s.set_ylabel(f"y, [{spacial_unit}]")
    ax_s.axis("equal")

    step = max(min(X.shape[0], X.shape[1]) // 25, 1)
    ax_s.quiver(
        X[::step, ::step],
        Y[::step, ::step],
        u[::step, ::step],
        v[::step, ::step],
        pivot="mid",
        scale=50,
    )

    fig.tight_layout()
    fig.savefig("./prediction/PINN_steady.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved steady prediction plot to ./prediction/PINN_steady.png")

    return {
        "x": x,
        "y": y,
        "spacial_unit": spacial_unit,
        "u": u,
        "v": v,
        "p": p,
        "speed": speed,
    }

# ----------------------------- plotting data ----------------------------------------------------------

def plot_structured_mesh(predictions: dict) -> None:
        
    # these are of torch tensor data type
    x = predictions['x']
    y = predictions['y']

    X, Y = np.meshgrid(x, y, indexing="ij")

    snapshots = [
        ("init", predictions["U_init"], predictions["V_init"], predictions["t_init"]),
        ("mid", predictions["U_mid"], predictions["V_mid"], predictions["t_mid"]),
        ("last", predictions["U_last"], predictions["V_last"], predictions["t_last"]),
    ]

    step = max(min(X.shape[0], X.shape[1]) // 25, 1)

    spacial_unit = predictions["spacial unit"]

    for label, u_t, v_t, t_val in snapshots:
        speed_t = np.hypot(u_t, v_t)

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        ax_u, ax_v, ax_s = axes

        cs1 = ax_u.contourf(X, Y, u_t, levels=50)
        fig.colorbar(cs1, ax=ax_u, fraction=0.046, pad=0.04)
        ax_u.set_title(rf"$u(x,y,t),\ t={t_val:.3f}$" + f" [{spacial_unit}/s]")
        ax_u.set_xlabel("x" + f" [{spacial_unit}]")
        ax_u.set_ylabel("y" + f" [{spacial_unit}]")
        ax_u.axis("equal")

        cs2 = ax_v.contourf(X, Y, v_t, levels=50)
        fig.colorbar(cs2, ax=ax_v, fraction=0.046, pad=0.04)
        ax_v.set_title(rf"$v(x,y,t),\ t={t_val:.3f}$" + f" [{spacial_unit}/s]")
        ax_v.set_xlabel("x" + f" [{spacial_unit}]")
        ax_v.set_ylabel("y" + f" [{spacial_unit}]")
        ax_v.axis("equal")

        cs3 = ax_s.contourf(X, Y, speed_t, levels=50)
        fig.colorbar(cs3, ax=ax_s, fraction=0.046, pad=0.04)
        ax_s.set_title(rf"$|U|(x,y,t),\ t={t_val:.3f}$" + f" [{spacial_unit}/s]")
        ax_s.set_xlabel("x" + f" [{spacial_unit}]")
        ax_s.set_ylabel("y" + f" [{spacial_unit}]")
        ax_s.axis("equal")
        ax_s.quiver(
            X[::step, ::step], Y[::step, ::step],
            u_t[::step, ::step], v_t[::step, ::step],
            pivot='mid', scale=50
        )

        fig.tight_layout()
        fig.savefig(f"./prediction/PINN_{label}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

def plot_unstructured_mesh(values: dict, out_dir: str = "./prediction", file_name: str = "pinn") -> None:
    """
    Save 3 snapshot plots (u, v, speed) for init/mid/last times on an unstructured mesh.
    Expected keys:
      x, y, U_init, V_init, U_mid, V_mid, U_last, V_last, t_init, t_mid, t_last
    """

    os.makedirs(out_dir, exist_ok=True)

    x = np.asarray(values["x"]).reshape(-1)
    y = np.asarray(values["y"]).reshape(-1)
    tri = mtri.Triangulation(x, y)

    spacial_unit = values["spacial unit"]

    snapshots = [
        ("init", np.asarray(values["U_init"]).reshape(-1), np.asarray(values["V_init"]).reshape(-1), float(values["t_init"])),
        ("mid", np.asarray(values["U_mid"]).reshape(-1), np.asarray(values["V_mid"]).reshape(-1), float(values["t_mid"])),
        ("last", np.asarray(values["U_last"]).reshape(-1), np.asarray(values["V_last"]).reshape(-1), float(values["t_last"])),
    ]

    q_step = max(x.size // 800, 1)
    q_idx = np.arange(0, x.size, q_step)

    for label, u_t, v_t, t_val in snapshots:
        if not (u_t.size == v_t.size == x.size):
            raise ValueError(
                f"Snapshot size mismatch for '{label}': "
                f"x={x.size}, u={u_t.size}, v={v_t.size}"
            )

        speed_t = np.hypot(u_t, v_t)

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        ax_u, ax_v, ax_s = axes

        cs1 = ax_u.tricontourf(tri, u_t, levels=50)
        fig.colorbar(cs1, ax=ax_u, fraction=0.046, pad=0.04)
        ax_u.set_title(rf"$u(x,y,t),\ t={t_val:.3f}$" + f" [{spacial_unit}/s]")
        ax_u.set_xlabel("x" + f" [{spacial_unit}]")
        ax_u.set_ylabel("y" + f" [{spacial_unit}]")
        ax_u.axis("equal")

        cs2 = ax_v.tricontourf(tri, v_t, levels=50)
        fig.colorbar(cs2, ax=ax_v, fraction=0.046, pad=0.04)
        ax_v.set_title(rf"$v(x,y,t),\ t={t_val:.3f}$" + f" [{spacial_unit}/s]")
        ax_v.set_xlabel("x" + f" [{spacial_unit}]")
        ax_v.set_ylabel("y" + f" [{spacial_unit}]")
        ax_v.axis("equal")

        cs3 = ax_s.tricontourf(tri, speed_t, levels=50)
        fig.colorbar(cs3, ax=ax_s, fraction=0.046, pad=0.04)
        ax_s.set_title(rf"$|U|(x,y,t),\ t={t_val:.3f}$" + f" [{spacial_unit}/s]")
        ax_s.set_xlabel("x" + f" [{spacial_unit}]")
        ax_s.set_ylabel("y" + f" [{spacial_unit}]")
        ax_s.axis("equal")
        ax_s.quiver(
            x[q_idx],
            y[q_idx],
            u_t[q_idx],
            v_t[q_idx],
            pivot="mid",
            scale=50,
        )

        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{file_name}_{label}.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)

# ----------------------------- anumating data ----------------------------------------------------------

def animate_structured_mesh(predictions_all: dict) -> None:
        
        x = predictions_all["x"]          # shape (Nx,)
        y = predictions_all["y"]          # shape (Ny,)
        t = predictions_all["t"]          # shape (Nt,)
        u = predictions_all["u"]          # shape (Nx, Ny, Nt)
        v = predictions_all["v"]          # shape (Nx, Ny, Nt)
        p = predictions_all["p"]          # shape (Nx, Ny, Nt)

        spacial_unit = predictions_all["spacial unit"]

        Nt = t.shape[0]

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
        ax_u.set_title(r"$u(x,y,t)$" + f" [{spacial_unit}/s]")
        ax_u.set_xlabel("x" + f" [{spacial_unit}]")
        ax_u.set_ylabel("y" + f" [{spacial_unit}]")
        fig.colorbar(im_u, ax=ax_u, fraction=0.046, pad=0.04)

        im_v = ax_v.imshow(
            v[:, :, 0].T,
            extent=extent,
            origin="lower",
            aspect="equal",
            vmin=v_min,
            vmax=v_max,
        )
        ax_v.set_title(r"$v(x,y,t)$" + f" [{spacial_unit}/s]")
        ax_v.set_xlabel("x" + f" [{spacial_unit}]")
        ax_v.set_ylabel("y" + f" [{spacial_unit}]")
        fig.colorbar(im_v, ax=ax_v, fraction=0.046, pad=0.04)

        im_p = ax_p.imshow(
            p[:, :, 0].T,
            extent=extent,
            origin="lower",
            aspect="equal",
            vmin=p_min,
            vmax=p_max,
        )
        ax_p.set_title(r"$p(x,y,t)$" + f" [N/{spacial_unit}2]")
        ax_p.set_xlabel("x" + f" [{spacial_unit}]")
        ax_p.set_ylabel("y" + f" [{spacial_unit}]")
        fig.colorbar(im_p, ax=ax_p, fraction=0.046, pad=0.04)

        plt.tight_layout()


        def update(frame_idx):
            im_u.set_array(u[:, :, frame_idx].T)
            im_v.set_array(v[:, :, frame_idx].T)
            im_p.set_array(p[:, :, frame_idx].T)

            t_val = float(t[frame_idx])
            ax_u.set_title(rf"$u(x,y,t) [{spacial_unit}/s],\ t={t_val:.3f}$")
            ax_v.set_title(rf"$v(x,y,t) [{spacial_unit}/s],\ t={t_val:.3f}$")
            ax_p.set_title(rf"$p(x,y,t)[N/{spacial_unit}2],\ t={t_val:.3f}$")

            return [im_u, im_v, im_p]

        anim = FuncAnimation(
            fig,
            update,
            frames=Nt,
            interval=200,   # ms between frames
            blit=True,
        )

        # Use PillowWriter -> save as GIF (no ffmpeg needed)
        writer = PillowWriter(fps=5)
        anim.save("./prediction/pinn_flow_uvp.gif", writer=writer)
        plt.close(fig)
        print("Animation saved to ./prediction/pinn_flow_uvp.gif")

def animate_unstructured_mesh(values_all: dict,                       
                              folder: str = "./prediction",
                              file_name: str = "pinn"
                              ) -> None:
    """
    Save a GIF animation for (u, v, p) on an unstructured mesh.
    Accepted input shapes:
      1) flattened arrays for x, y, t, u, v, p all of length N_total
      2) x,y: (n_space,), t: (nt,), and u,v,p: (n_space, nt) (or (nt, n_space))
    """

    x_raw = np.asarray(values_all["x"]).reshape(-1)
    y_raw = np.asarray(values_all["y"]).reshape(-1)
    t_raw = np.asarray(values_all["t"]).reshape(-1)

    u_raw = np.asarray(values_all["u"]).reshape(-1)
    v_raw = np.asarray(values_all["v"]).reshape(-1)
    p_raw = np.asarray(values_all["p"]).reshape(-1)

    x, y, t, u = to_space_time_from_flat(x_raw, y_raw, t_raw, u_raw)
    _, _, _, v = to_space_time_from_flat(x_raw, y_raw, t_raw, v_raw)
    _, _, _, p = to_space_time_from_flat(x_raw, y_raw, t_raw, p_raw)

    spacial_unit = values_all["spacial unit"]

    tri = mtri.Triangulation(x, y)
    nt = t.size

    u_min, u_max = float(np.nanmin(u)), float(np.nanmax(u))
    v_min, v_max = float(np.nanmin(v)), float(np.nanmax(v))
    p_min, p_max = float(np.nanmin(p)), float(np.nanmax(p))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    ax_u, ax_v, ax_p = axes

    im_u = ax_u.tripcolor(tri, u[:, 0], shading="gouraud", vmin=u_min, vmax=u_max)
    ax_u.set_title(r"$u(x,y,t)$" + f" [{spacial_unit}/s]")
    ax_u.set_xlabel("x" + f" [{spacial_unit}]")
    ax_u.set_ylabel("y" + f" [{spacial_unit}]")
    ax_u.set_aspect("equal", adjustable="box")
    fig.colorbar(im_u, ax=ax_u, fraction=0.046, pad=0.04)

    im_v = ax_v.tripcolor(tri, v[:, 0], shading="gouraud", vmin=v_min, vmax=v_max)
    ax_v.set_title(r"$v(x,y,t)$" + f" [{spacial_unit}/s]")
    ax_v.set_xlabel("x" + f" [{spacial_unit}]")
    ax_v.set_ylabel("y" + f" [{spacial_unit}]")
    ax_v.set_aspect("equal", adjustable="box")
    fig.colorbar(im_v, ax=ax_v, fraction=0.046, pad=0.04)

    im_p = ax_p.tripcolor(tri, p[:, 0], shading="gouraud", vmin=p_min, vmax=p_max)
    ax_p.set_title(r"$p(x,y,t)$" + f" [{spacial_unit}/s]")
    ax_p.set_xlabel("x" + f" [{spacial_unit}]")
    ax_p.set_ylabel("y" + f" [{spacial_unit}]")
    ax_p.set_aspect("equal", adjustable="box")
    fig.colorbar(im_p, ax=ax_p, fraction=0.046, pad=0.04)

    plt.tight_layout()

    def update(frame_idx: int):
        im_u.set_array(u[:, frame_idx])
        im_v.set_array(v[:, frame_idx])
        im_p.set_array(p[:, frame_idx])

        t_val = float(t[frame_idx])
        ax_u.set_title(rf"$u(x,y,t),\ t={t_val:.3f}$" + f" [{spacial_unit}/s]")
        ax_v.set_title(rf"$v(x,y,t),\ t={t_val:.3f}$" + f" [{spacial_unit}/s]")
        ax_p.set_title(rf"$p(x,y,t),\ t={t_val:.3f}$" + f" [{spacial_unit}/s]")
        return [im_u, im_v, im_p]

    anim = FuncAnimation(fig, update, frames=nt, interval=200, blit=True)

    out_gif = f"{folder}/{file_name}_flow_uvp.gif"
    os.makedirs(os.path.dirname(out_gif) or ".", exist_ok=True)
    save_animation(anim, out_gif, fps=5)
    print(f"Animation saved to {out_gif}")

# ----------------------------- other ----------------------------------------------------------

def plot_animate_benchmark() -> dict:
    """
    Load benchmark data for the experiment, if available.
    Expected to return a dict with keys like "x", "y", "t", "u", "v", "p" containing numpy arrays.
    """
    benchmark = read_benchmark(exp = "experiment_2", 
                            filename="tube_wout_s_par",
                            tTerminal=5.0,
                            dt=0.5)
    
    snapshots = snapshot_unstructured_mesh(
        x=benchmark["x"],
        y=benchmark["y"],
        t=benchmark["t"],
        spacial_unit=benchmark["spacial unit"],
        u=benchmark["u"],
        v=benchmark["v"],
        p=benchmark["p"],
    )

    plot_unstructured_mesh(values=snapshots, file_name= "benchmark")

    animate_unstructured_mesh(values_all=benchmark, file_name="benchmark")

