import time
import torch
import torch.nn as nn
from typing import Any, Optional, Callable

from core.data_sampling import sample_adaptive, sample_adaptive_steady, sample_collocation
from core.helpers import (
    set_seed,
    get_device, 
    load_config,
    save_sample_points_plot,

    inlet_bc_u_v, 
    outlet_bc_p,
    wall_bc_u_v,
    simple_ic_u_v,

    make_stenosis_geom,
    mesh,
    masks,
    plot_losses,
    plot_losses_stacked
)
from core.model import PINN_NavierStokes, SteadyPINN_NavierStokes

class Trainer:
    def __init__(
        self,
        geom_params: dict[str, Any],
        *,
        config: Optional[dict[str, Any]] = None,
    ):

        self.config = config or load_config()

        self.device = get_device()
        self.dtype = getattr(torch, str(self.config.get("ftype")).split(".")[-1])
        torch.set_default_dtype(self.dtype)

        # ------- physics configs ------------------
        self.phys_config = self.config["experiments"][self.config.get("experiment")]

        print(f"\nConfigurations: \n{self.phys_config}")

        self.lb = torch.tensor(self.phys_config.get("lb"), dtype=self.dtype, device=self.device) # shape is [3]
        self.ub = torch.tensor(self.phys_config.get("ub"), dtype=self.dtype, device=self.device) # shape is [3]

        self.geom = make_stenosis_geom(
            self.lb, self.ub,
            severity=float(geom_params["severity"]),
            x_center=float(geom_params["x_center"]),
            width=float(geom_params["width"]),
        )
        self.radius_fn = self.geom["radius"]
        self.normal_top_fn = self.geom["normal_top"]
        self.normal_bot_fn = self.geom["normal_bottom"]

        # ------- sampling configs --------------------
        samp = self.config.get("sampling")
        if not self.config.get("test_run"):
            self.sampling_type = samp.get("type")
            self.n_f = samp.get("num_interior")
            self.n_bc_inlet = samp.get("num_inlet")
            self.n_bc_outlet = samp.get("num_outlet")
            self.n_bc_wall = samp.get("num_walls")
            self.n_ic = samp.get("num_initial")
            self.resample_every = samp.get("resample_every")
            if self.n_bc_wall % 2 != 0:
                self.n_bc_wall += 1  # keep walls split evenly
            self.adaptive = samp.get("adaptive")
            self.adaptive_start = samp.get("adaptive_start")        
        else:
            self.n_f = 10
            self.n_bc_inlet = 10
            self.n_bc_outlet = 10
            self.n_bc_wall = 10
            self.n_ic = 10
            self.resample_every = 25
            self.adaptive = True
            self.adaptive_start = 50        

        self.save_resampled_points = samp.get("save_resampled_points_plot")
        self.sampling_type = samp.get("type")

        # ------- training & NN configs ---------------------
        training_config = self.config.get("training")
        loss_weights = (
            training_config.get("physics_weight"),
            training_config.get("bc_weight"),
            training_config.get("ic_weight"),
            training_config.get("bc_walls_weight")
        )
        self.w_phys, self.w_bc, self.w_ic, self.wall_weight = [float(w) for w in loss_weights]

        self.nondimensionlize = self.config.get("neural_network").get("nondimensionalize")

        self.model = PINN_NavierStokes(
            lb=self.lb.clone(),
            ub=self.ub.clone(),
            nu=float(self.phys_config.get("viscosity")),
            rho=float(self.phys_config.get("density")),
            max_vel=float(self.phys_config.get("max_vel")),
            spacial_unit=self.phys_config.get("spacial_unit"),
            nn_config=self.config.get("neural_network"),            
        ).to(self.device)

        self.adam_itt = training_config.get("adam_itt") if not self.config.get("test_run") else 200
        self.lbfgs_itt = training_config.get("lbfgs_itt") if not self.config.get("test_run") else 5
        self.lbfgs_max_iter = training_config.get("lbfgs_max_iter")
        self.adam_lr = training_config.get("adam_lr")
        self.lbfgs_lr = training_config.get("lbfgs_lr")

        self.log_every = training_config.get("log_every") if not self.config.get("test_run") else 5

        # initial sample
        self.resample_points(adaptive=False, itt=0)

    # --------------------------- sampling ---------------------------

    @staticmethod
    def _as_leaf(x: torch.Tensor) -> torch.Tensor:
        # no need to clone, detach, require grad, add device, add dtype
        # since it's done in self.model.forward
        return x.reshape(-1, 1)

    @staticmethod
    def _time_sorted(x, y, t, device):
        idxs = torch.argsort(t, device=device,dim=0).squeeze()
        inv = torch.empty_like(idxs)
        inv[idxs] = torch.arange(idxs.numel(), device=device)

        return x[idxs], y[idxs], t[idxs], inv
     
    def resample_points(
        self,
        *,
        adaptive: bool,
        points: Optional[torch.Tensor] = None,
        losses: Optional[torch.Tensor] = None,
        itt: int
    ) -> None:
        
        """
        Generates new points and adds training attributes to the Trainer class             shapes
        self.xf - interior points (can be sampled adaptive to residuals)                   [self.n_f, 1]
        self.x_ic - points at t=0                                                          [self.n_bc_inlet, 1]
        self.x_in - points at the inlet                                                    [self.n_bc_outlet, 1]
        self.x_out - points at the outlet                                                  [self.n_bc_wall, 1]
        self.x_wall - points at the top and bottom walls                                   [self.n_bc_inlet, 1]
        same w.r.t. y and t          

        each of points generated randomly or via LHS
        hence data should't be meshed and is ready for 
        concatenate[x, y, t] samples
        """
        
        # ---------- interior ----------------------
        if adaptive:
            if points is None or losses is None:
                raise ValueError("adaptive resampling requires `points` and `losses`")
            x_f, y_f, t_f = sample_adaptive(
                self.n_f,
                points=points,
                scores=losses,
                radius_fn=self.radius_fn,
                lb=self.lb,
                ub=self.ub,
                device=self.device,
            )
        else:
            x_f, y_f, t_f = sample_collocation(
                self.n_f,
                self.radius_fn,
                lb=self.lb,
                ub=self.ub,
                device=self.device,
                sampling_type=self.sampling_type,
            )

        self.x_f = self._as_leaf(x_f)
        self.y_f = self._as_leaf(y_f)
        self.t_f = self._as_leaf(t_f)

        # ----------- initial (t=0) -----------------
        x_ic, y_ic, _ = sample_collocation(
            self.n_ic,
            self.radius_fn,
            lb=self.lb,
            ub=self.ub,
            device=self.device,
            sampling_type=self.sampling_type,
        )
        t_ic = torch.full_like(x_ic, self.lb[2])
        self.x_ic = self._as_leaf(x_ic)
        self.y_ic = self._as_leaf(y_ic)
        self.t_ic = self._as_leaf(t_ic)

        # --------- inlet x=0 & uniform t ----------
        # this is a silent incorrectness, because y_in is sampled condidering any x (not just inlet)
        # since vessel is stenosed, eventually at the inlet we will have points clustered near the center
        # hence the model can cheat near walls in the inlet 
        # this is inaccaptable if R(x) > R(x_in) for some x (not the case for stenosis though)
        # same for outlet

        print("n inlet", self.n_bc_inlet)
        _, y_in, _ = sample_collocation(
            self.n_bc_inlet,
            self.radius_fn,
            lb=self.lb,
            ub=self.ub,
            device=self.device,
            sampling_type=self.sampling_type,
        )

        t_in = torch.linspace(self.lb[2], self.ub[2], self.n_bc_inlet + 1, device=self.device, dtype=self.dtype)
        t_in = t_in[1:] # drop t=0 to avoid overlap with IC
        x_in = torch.full_like(t_in, self.lb[0])
        self.x_in = self._as_leaf(x_in)
        self.y_in = self._as_leaf(y_in)
        self.t_in = self._as_leaf(t_in)

        # --------- outlet x=L & uniform t ----------
        _, y_out, _ = sample_collocation(
            self.n_bc_outlet,
            self.radius_fn,
            lb=self.lb,
            ub=self.ub,
            device=self.device,
            sampling_type=self.sampling_type,
        )

        t_out = torch.linspace(self.lb[2], self.ub[2], self.n_bc_outlet+1, device=self.device, dtype=self.dtype)
        t_out = t_out[1:]
        x_out = torch.full_like(t_out, self.ub[0])
        self.x_out = self._as_leaf(x_out)
        self.y_out = self._as_leaf(y_out)
        self.t_out = self._as_leaf(t_out)

        # ---------- walls y = +-R(x) & uniform t ------
        n_half = self.n_bc_wall // 2
        x_wall, _, _ = sample_collocation(
            n_half,
            self.radius_fn,
            lb = self.lb,
            ub=self.ub,
            device=self.device,
            sampling_type=self.sampling_type,
        )
        r_wall = self.radius_fn(x_wall)
        y_top = +r_wall
        y_bot = -r_wall
        
        t_wall = torch.linspace(self.lb[2], self.ub[2], n_half+1, device=self.device, dtype=self.dtype)
        t_wall = t_wall[1:]
        self.x_wall = self._as_leaf(torch.cat([x_wall, x_wall], dim=0))
        self.t_wall = self._as_leaf(torch.cat([t_wall, t_wall], dim=0))
        self.y_wall = self._as_leaf(torch.cat([y_top, y_bot], dim=0))

        if self.save_resampled_points:
            pass
            # save_sample_points_plot(
            #     self.x_f, self.y_f, 
            #     self.x_ic, self.y_ic, 
            #     self.x_in, self.y_in, 
            #     self.x_out, self.y_out, 
            #     self.x_wall, self.y_wall, 
            #     self.lb, self.ub, radius_fn=self.radius_fn, itt=itt)


    def loss_fn(self, *, return_pointwise: bool = False, eval: bool = False):
        """
        Docstring for loss_fn
        
        returns 
        total_loss as a torch.Tensor of shape [], e.g. tensor(131.9316, grad_fn=<AddBackward0>)
        logs is a dictionary with keys ['total', 'phys', 'bc', 'ic', 'bc_in', 'bc_out', 'bc_wall', 'u_t', 'v_t', 'conv_u', 'conv_v', 'p_x', 'p_y', 'lap_u', 'lap_v']
        where each item is a float
        """

        mse = nn.MSELoss()

        # ----------- momentum equations' losses (interior points) ---------------------
        f_u, f_v, ((x_f2, y_f2, t_f2), _, _, _, _), terms = self.model.pde_residual(torch.cat([self.x_f, self.y_f, self.t_f], dim=1))
        phys_loss = f_u.square().mean() + f_v.square().mean()
        r_point = (f_u.square() + f_v.square()).detach().reshape(-1)
        points = torch.cat([self.x_f.detach(), self.y_f.detach(), self.t_f.detach()], dim=1)

        if eval:
            x_f2 = x_f2.reshape(-1)
            y_f2 = y_f2.reshape(-1)
            t_f2 = t_f2.reshape(-1)

            fu_abs = f_u.abs().detach().reshape(-1).cpu()
            fv_abs = f_v.abs().detach().reshape(-1).cpu()

            plot_interior_residuals(x_f2.clone().detach(), y_f2.clone().detach(), t_f2.clone().detach(), fu_abs, fv_abs)

        # ----------- initial condition's losses --------------------------------------
        _, (u_ic_pred, v_ic_pred, _), _ = self.model(torch.cat([self.x_ic, self.y_ic, self.t_ic], dim=1), compute_gradients=False)
        u_ic_true, v_ic_true = simple_ic_u_v(self.x_ic, self.y_ic) # all of shape self.n_ic

        ic_loss = mse(u_ic_pred.reshape(-1, 1), u_ic_true) + mse(v_ic_pred.reshape(-1, 1), v_ic_true)

        if eval:
            err = (u_ic_pred.reshape(-1, 1) - u_ic_true).abs() + (v_ic_pred.reshape(-1, 1) - v_ic_true).abs()

            xic = self.x_ic.reshape(-1)
            yic = self.y_ic.reshape(-1)
            err = err.detach().reshape(-1)

            plot_ic_residuals(xic.clone().detach(), yic.clone().detach(), err)

        # ----------- inlet BC's losses ----------------------------------------------
        _, (u_in_pred, v_in_pred, _), _ = self.model(torch.cat([self.x_in, self.y_in, self.t_in], dim=1), compute_gradients=False)
        U_max = 1.0 if self.nondimensionlize else self.model.U
        u_in_true, v_in_true = inlet_bc_u_v(self.x_in, self.y_in, self.radius_fn, U_max = U_max) 

        bc_in_loss = mse(u_in_pred.reshape(-1, 1), u_in_true) + mse(v_in_pred.reshape(-1, 1), v_in_true)

        if eval:
            err = (u_in_pred.reshape(-1, 1) - u_in_true).abs() + (v_in_pred.reshape(-1, 1) - v_in_true).abs()
    
            yin = self.y_in.reshape(-1)
            tin = self.t_in.reshape(-1)
            err = err.detach().reshape(-1)

            plot_inlet_residuals(yin.clone().detach(), tin.clone().detach(), err)

        # ------------ outlet BC: p=0 ------------------------------------------------
        _, (_, _, p_out_pred), d_out = self.model(torch.cat([self.x_out, self.y_out, self.t_out], dim=1), compute_gradients=True)
        p_out_true = outlet_bc_p(self.x_out)
        p_loss = mse(p_out_pred.reshape(-1, 1), p_out_true)
        outlet_grad_loss = mse(d_out["u_x"], torch.zeros_like(d_out["u_x"])) + mse(d_out["v_x"], torch.zeros_like(d_out["v_x"]))
        bc_out_loss = p_loss + outlet_grad_loss # if du/dx=dv/dx=0 

        if eval:
            p_err = (p_out_pred.reshape(-1, 1) - p_out_true).abs().reshape(-1).cpu()
            grad_err = (d_out["u_x"].abs() + d_out["v_x"].abs()).reshape(-1).cpu()

            yout = self.y_out.reshape(-1)
            tout = self.t_out.reshape(-1)
            p_err = p_err.detach().reshape(-1)
            grad_err = grad_err.detach().reshape(-1)

            plot_outlet_residuals(yout.clone().detach(), tout.clone().detach(), p_err, grad_err)

        # ------------- no-slip walls ----------------------------------------------------
        _, (u_w_pred, v_w_pred, _), d_wall = self.model(torch.cat([self.x_wall, self.y_wall, self.t_wall], dim=1), compute_gradients=True)
        u_w_true, v_w_true = wall_bc_u_v(self.x_wall)
        bc_wall_loss = mse(u_w_pred.reshape(-1, 1), u_w_true) + mse(v_w_pred.reshape(-1, 1), v_w_true)
        err = (u_w_pred.reshape(-1, 1) - u_w_true).abs() + (v_w_pred.reshape(-1, 1) - v_w_true).abs()

        # ------------- zero normal pressure on walls ------------------------------------
        if bool(self.phys_config.get("no_wall_flux")):
            alpha_dp = float(self.phys_config.get("no_wall_flux_weight"))
            p_x_wall = d_wall["p_x"]
            p_y_wall = d_wall["p_y"]
            n_half = self.n_bc_wall // 2

            # Split + sort by x for stable normals evaluation
            x_top = self.x_wall[:n_half]
            x_bot = self.x_wall[n_half:]
            order_top = torch.argsort(x_top[:, 0])
            order_bot = torch.argsort(x_bot[:, 0])

            p_x_top = p_x_wall[:n_half][order_top]
            p_y_top = p_y_wall[:n_half][order_top]
            p_x_bot = p_x_wall[n_half:][order_bot]
            p_y_bot = p_y_wall[n_half:][order_bot]

            n_top = self.normal_top_fn(x_top[order_top])
            n_bot = self.normal_bot_fn(x_bot[order_bot])

            dpdn_top = p_x_top * n_top[:, 0:1] + p_y_top * n_top[:, 1:2]
            dpdn_bot = p_x_bot * n_bot[:, 0:1] + p_y_bot * n_bot[:, 1:2]
            dpdn = torch.cat([dpdn_top, dpdn_bot], dim=0)
            bc_wall_loss = bc_wall_loss + alpha_dp * mse(dpdn, torch.zeros_like(dpdn))

        if eval:
            xw = self.x_wall.reshape(-1)
            yw = self.y_wall.reshape(-1)
            tw = self.t_wall.reshape(-1)
            err = err.detach().reshape(-1)

            plot_wall_residuals(xw.clone().detach(), yw.clone().detach(), tw.clone().detach(), uv_err=err, p_err=None)


        bc_loss = bc_in_loss + bc_out_loss + bc_wall_loss
        total_loss = self.w_phys * phys_loss + self.w_bc * bc_loss + self.w_ic * ic_loss

        logs = {
            "total": float(total_loss.detach()),
            "phys": float(phys_loss.detach()),
            "bc": float(bc_loss.detach()),
            "ic": float(ic_loss.detach()),
            "bc_in": float(bc_in_loss.detach()),
            "bc_out": float(bc_out_loss.detach()),
            "bc_wall": float(bc_wall_loss.detach()),
            **terms,
        }

        if return_pointwise:
            return total_loss, logs, points, r_point
        return total_loss, logs

    def train(self):
        """"
        trains the network
        return a history of various losses and momentum equation terms where each is a list of floats 
        of length equal to the number of logged iterations (Adam + LBFGS)
        """

        t0 = time.time()
        total_losses: list[float] = []
        bc_losses: list[float] = []
        ic_losses: list[float] = []
        momentum_losses: list[float] = []

        u_t: list[float] = []
        v_t: list[float] = []
        conv_u: list[float] = []
        conv_v: list[float] = []
        p_x: list[float] = []
        p_y: list[float] = []
        lap_u: list[float] = []
        lap_v: list[float] = []

        # Adam
        opt = torch.optim.Adam(self.model.parameters(), lr=self.adam_lr)
        points: Optional[torch.Tensor] = None
        r_point: Optional[torch.Tensor] = None

        for it in range(self.adam_itt):
            opt.zero_grad(set_to_none=True)

            if self.adaptive and it + 1 != self.adam_itt:
                loss, logs, points, r_point = self.loss_fn(return_pointwise=True, eval=False)
            elif self.adaptive and it + 1 == self.adam_itt:
                print("Training evaluation!")
                loss, logs, points, r_point = self.loss_fn(return_pointwise=True, eval=False)
            elif not self.adaptive and it + 1 != self.adam_itt:
                loss, logs = self.loss_fn(return_pointwise=False, eval=False)
            else:
                print("Training evaluation!")
                loss, logs = self.loss_fn(return_pointwise=False, eval=False)

            loss.backward()
            opt.step()

            if it % self.resample_every == 0 and it>0:
                if self.adaptive and it >= self.adaptive_start and points is not None and r_point is not None:
                    self.resample_points(adaptive=True, points=points, losses=r_point, itt=it)
                    print(f"\n[sampling] adaptive resampling started at it={self.adaptive_start}")
                else:
                    self.resample_points(adaptive=False, itt=it) 
                    print(f"\n[sampling] adaptive resampling starts at it={self.adaptive_start}")

            total_losses.append(loss.clone().detach().item())
            bc_losses.append(logs["bc"])
            ic_losses.append(logs["ic"])
            momentum_losses.append(logs["phys"])

            u_t.append(logs['u_t'])
            v_t.append(logs['v_t'])
            conv_u.append(logs['conv_u'])
            conv_v.append(logs['conv_v'])
            p_x.append(logs['p_x'])
            p_y.append(logs['p_y'])
            lap_u.append(logs['lap_u'])
            lap_v.append(logs['lap_v'])

            if it % max(1, self.log_every) == 0:
                elapsed = time.time() - t0
                print(
                    f"\n[Adam] it={it:6d}/{self.adam_itt} "
                    f"loss={logs['total']:.3e} "
                    f"phys={logs['phys']:.3e} "
                    f"bc={logs['bc']:.3e} "
                    f"ic={logs['ic']:.3e} "
                    f"time={elapsed:.1f}s"
                )
                if "u_t" in logs:
                    print(
                        f"  u_t={logs['u_t']:.3e} "
                        f"v_t = {logs['v_t']:3e}  "
                        f"conv_u={logs['conv_u']:.3e} "
                        f"conv_v={logs['conv_v']:.3e} "
                        f"p_x={logs['p_x']:.3e} "
                        f"p_y={logs['p_y']:.3e} "
                        f"lap_u={logs['lap_u']:.3e} "
                        f"lap_v={logs['lap_v']:.3e}"
                    )  

        # LBFGS
        lbfgs_start = time.time()

        print("\nStarting LBFGS optimization...", self.lbfgs_max_iter)

        opt_lbfgs = torch.optim.LBFGS(self.model.parameters(), lr=self.lbfgs_lr, 
                                      line_search_fn='strong_wolfe', max_iter=self.lbfgs_max_iter
                                     , tolerance_grad=1e-15, tolerance_change=1e-15
                                    )

        last_logs: dict[str, Any] = {}
        last_loss: float = 0.0

        for it in range(self.lbfgs_itt):

            def closure():
                opt_lbfgs.zero_grad(set_to_none=True)
                loss, logs = self.loss_fn(return_pointwise=False)
                loss.backward()
                closure.last_logs = logs
                closure.last_loss = float(loss.item())
                return loss

            opt_lbfgs.step(closure)

            if it % max(self.log_every // 10, 1) == 0:
                elapsed = time.time() - t0
                print(
                    f"\n[LBFGS] it={it:6d}/{self.lbfgs_itt} "
                    f"loss={closure.last_logs.get('total'):.3e} "
                    f"phys={closure.last_logs.get('phys'):.3e} "
                    f"bc={closure.last_logs.get('bc'):.3e} "
                    f"ic={closure.last_logs.get('ic'):.3e} "
                    f"time={elapsed:.1f}s"
                )
                print(
                    f"  u_t={closure.last_logs.get('u_t'):.3e} "
                    f"v_t = {closure.last_logs.get('v_t'):3e}  "
                    f"conv_u={closure.last_logs.get('conv_u'):.3e} "
                    f"conv_v={closure.last_logs.get('conv_v'):.3e} "
                    f"p_x={closure.last_logs.get('p_x'):.3e} "
                    f"p_y={closure.last_logs.get('p_y'):.3e} "
                    f"lap_u={closure.last_logs.get('lap_u'):.3e} "
                    f"lap_v={closure.last_logs.get('lap_v'):.3e}"
                    )  

                total_losses.append(closure.last_logs.get("total"))
                bc_losses.append(closure.last_logs.get("bc"))
                ic_losses.append(closure.last_logs.get("ic"))
                momentum_losses.append(closure.last_logs.get("phys"))

                u_t.append(closure.last_logs['u_t'])
                v_t.append(closure.last_logs['v_t'])
                conv_u.append(closure.last_logs['conv_u'])
                conv_v.append(closure.last_logs['conv_v'])
                p_x.append(closure.last_logs['p_x'])
                p_y.append(closure.last_logs['p_y'])
                lap_u.append(closure.last_logs['lap_u'])
                lap_v.append(closure.last_logs['lap_v'])

        t1 = time.time()
        print(f"\nTotal training time: {t1 - t0:.1f} s")
        print(f"Adam time: {lbfgs_start - t0:.1f} s")
        print(f"LBFGS time: {t1 - lbfgs_start:.1f} s")

        return (total_losses, bc_losses, ic_losses, momentum_losses), (u_t, v_t, conv_u, conv_v, p_x, p_y, lap_u, lap_v)

    def predict(
        self,
        x_raw: torch.Tensor,
        y_raw: torch.Tensor,
        t_raw: torch.Tensor,
        meshed: bool,
        chunk_t: Optional[int] = None,
    ):
        """
        the datapoints must be in meshed format, aka [ x[i],y[i],t[i] ] is a sample[i]
        that will get [ u[i], v[i], p[i] ] as an output

        returns      shape
        x_star       [nx*ny*nt, 1]
        y_star       [nx*ny*nt, 1]
        t_star       [nx*ny*nt, 1]
        u_pred       [nx*ny*nt, 1]
        v_pred       [nx*ny*nt, 1]
        p_pred       [nx*ny*nt, 1]
        """

        if meshed:
            assert x_raw.shape == y_raw.shape == t_raw.shape 
            x = self._as_leaf(x_raw)
            y = self._as_leaf(y_raw)
            t = self._as_leaf(t_raw)
        else:
            assert x_raw.ndim == 1 and y_raw.ndim == 1 and t_raw.ndim == 1 
            x, y, t = mesh(x_raw, y_raw, t_raw, self.device)
            x = self._as_leaf(x)
            y = self._as_leaf(y)
            t = self._as_leaf(t)

        # time chunking isn't there
        # x, y, t, inverse_sort = self._time_sorted(x, y, t, self.device)
        
        (x_star, y_star, t_star), (u_pred, v_pred, p_pred), _ = self.model(torch.cat([x, y, t], dim=1), compute_gradients=False)

        return (x_star, y_star, t_star), u_pred, v_pred, p_pred

class TrainerSteady:
    def __init__(
        self,
        geom_params: dict[str, Any],
        *,
        config: Optional[dict[str, Any]] = None,
    ):

        self.config = config or load_config()

        self.device = get_device()
        self.dtype = getattr(torch, str(self.config.get("ftype")).split(".")[-1])
        torch.set_default_dtype(self.dtype)

        # ------- physics configs ------------------
        self.phys_config = self.config["experiments"][self.config.get("experiment")]

        print(f"\nConfigurations: \n{self.phys_config}")

        self.lb = torch.tensor(self.phys_config.get("lb"), dtype=self.dtype, device=self.device) # shape is [3]
        self.ub = torch.tensor(self.phys_config.get("ub"), dtype=self.dtype, device=self.device) # shape is [3]

        self.geom = make_stenosis_geom(
            self.lb, self.ub,
            severity=float(geom_params["severity"]),
            x_center=float(geom_params["x_center"]),
            width=float(geom_params["width"]),
        )
        self.radius_fn = self.geom["radius"]
        self.normal_top_fn = self.geom["normal_top"]
        self.normal_bot_fn = self.geom["normal_bottom"]

        # ------- sampling configs --------------------
        samp = self.config.get("sampling")
        if not self.config.get("test_run"):
            self.sampling_type = samp.get("type")
            self.n_f = samp.get("steady").get("num_interior")
            self.n_bc_inlet = samp.get("steady").get("num_inlet")
            self.n_bc_outlet = samp.get("steady").get("num_outlet")
            self.n_bc_wall = samp.get("steady").get("num_walls")
            self.resample_every = samp.get("resample_every")
            if self.n_bc_wall % 2 != 0:
                self.n_bc_wall += 1  # keep walls split evenly
            self.adaptive = 100000000 # samp.get("adaptive")
            self.adaptive_start = samp.get("adaptive_start")        
        else:
            self.n_f = 10
            self.n_bc_inlet = 10
            self.n_bc_outlet = 10
            self.n_bc_wall = 10
            self.resample_every = 25
            self.adaptive = True
            self.adaptive_start = 50        

        self.save_resampled_points = samp.get("steady").get("save_resampled_points_plot")
        self.sampling_type = samp.get("type")

        # ------- training & NN configs ---------------------
        training_config = self.config.get("training")
        loss_weights = (
            training_config.get("physics_weight"),
            training_config.get("bc_weight"),
            training_config.get("bc_walls_weight")
        )
        self.w_phys, self.w_bc, self.w_walls = [float(w) for w in loss_weights]

        self.model = SteadyPINN_NavierStokes(
            lb=self.lb[:2].clone(),
            ub=self.ub[:2].clone(),
            nu=float(self.phys_config.get("viscosity")),
            rho=float(self.phys_config.get("density")),
            max_vel=float(self.phys_config.get("max_vel")),
            spacial_unit=self.phys_config.get("spacial_unit"),
            nn_config=self.config.get("neural_network_steady"),            
        ).to(self.device)

        self.adam_itt = training_config.get("adam_itt") if not self.config.get("test_run") else 200
        self.lbfgs_itt = training_config.get("lbfgs_itt") if not self.config.get("test_run") else 5
        self.lbfgs_max_iter = training_config.get("lbfgs_max_iter")
        self.adam_lr = training_config.get("adam_lr")
        self.lbfgs_lr = training_config.get("lbfgs_lr")

        self.log_every = training_config.get("log_every") if not self.config.get("test_run") else 5

        # initial sample
        self.resample_points(adaptive=False, itt=0)

    # --------------------------- sampling ---------------------------

    @staticmethod
    def _as_leaf(x: torch.Tensor) -> torch.Tensor:
        # no need to clone, detach, require grad, add device, add dtype
        # since it's done in self.model.forward
        return x.reshape(-1, 1)

    def resample_points(
        self,
        *,
        adaptive: bool,
        points: Optional[torch.Tensor] = None,
        losses: Optional[torch.Tensor] = None,
        itt: int
    ) -> None:
        
        """
        Generates new points and adds training attributes to the Trainer class             shapes
        self.xf - interior points (can be sampled adaptive to residuals)                   [self.n_f, 1]
        self.x_ic - points at t=0                                                          [self.n_bc_inlet, 1]
        self.x_in - points at the inlet                                                    [self.n_bc_outlet, 1]
        self.x_out - points at the outlet                                                  [self.n_bc_wall, 1]
        self.x_wall - points at the top and bottom walls                                   [self.n_bc_inlet, 1]
        same w.r.t. y and t          

        each of points generated randomly or via LHS
        hence data should't be meshed and is ready for 
        concatenate[x, y, t] samples
        """
        
        # ---------- interior ----------------------
        if adaptive:
            if points is None or losses is None:
                raise ValueError("adaptive resampling requires `points` and `losses`")
            x_f, y_f = sample_adaptive_steady(
                self.n_f,
                points=points,
                scores=losses,
                radius_fn=self.radius_fn,
                lb=self.lb,
                ub=self.ub,
                device=self.device,
            )
        else:
            x_f, y_f, _ = sample_collocation(
                self.n_f,
                self.radius_fn,
                lb=self.lb,
                ub=self.ub,
                device=self.device,
                sampling_type=self.sampling_type,
            )

        self.x_f = self._as_leaf(x_f)
        self.y_f = self._as_leaf(y_f)

        # --------- inlet x=0 ----------
        # this is a silent incorrectness, because y_in is sampled condidering any x (not just inlet)
        # since vessel is stenosed, eventually at the inlet we will have points clustered near the center
        # hence the model can cheat near walls in the inlet 
        # this is inaccaptable if R(x) > R(x_in) for some x (not the case for stenosis though)
        # same for outlet

        _, y_in, _ = sample_collocation(
            self.n_bc_inlet,
            self.radius_fn,
            lb=self.lb,
            ub=self.ub,
            device=self.device,
            sampling_type=self.sampling_type,
        )

        x_in = torch.full((self.n_bc_inlet, ), self.lb[0])
        self.x_in = self._as_leaf(x_in)
        self.y_in = self._as_leaf(y_in)

        # --------- outlet x=L & uniform t ----------
        _, y_out, _ = sample_collocation(
            self.n_bc_outlet,
            self.radius_fn,
            lb=self.lb,
            ub=self.ub,
            device=self.device,
            sampling_type=self.sampling_type,
        )

        x_out = torch.full((self.n_bc_outlet, ), self.ub[0])
        self.x_out = self._as_leaf(x_out)
        self.y_out = self._as_leaf(y_out)

        # ---------- walls y = +-R(x) & uniform t ------
        n_half = self.n_bc_wall // 2
        x_wall, _, _ = sample_collocation(
            n_half,
            self.radius_fn,
            lb = self.lb,
            ub=self.ub,
            device=self.device,
            sampling_type=self.sampling_type,
        )
        r_wall = self.radius_fn(x_wall)
        y_top = +r_wall
        y_bot = -r_wall
        
        self.x_wall = self._as_leaf(torch.cat([x_wall, x_wall], dim=0))
        self.y_wall = self._as_leaf(torch.cat([y_top, y_bot], dim=0))

        if self.save_resampled_points:
            save_sample_points_plot(
                self.x_f, self.y_f, 
                x_ic=None, y_ic=None, 
                x_in = self.x_in, y_in = self.y_in, 
                x_out = self.x_out, y_out = self.y_out, 
                x_wall = self.x_wall, y_wall = self.y_wall, 
                lb = self.lb, ub = self.ub, radius_fn=self.radius_fn, itt=itt)


    def loss_fn(self, *, return_pointwise: bool = False, eval: bool = False):
        """
        Docstring for loss_fn
        
        returns 
        total_loss as a torch.Tensor of shape [], e.g. tensor(131.9316, grad_fn=<AddBackward0>)
        logs is a dictionary with keys ['total', 'phys', 'bc', 'ic', 'bc_in', 'bc_out', 'bc_wall', 'u_t', 'v_t', 'conv_u', 'conv_v', 'p_x', 'p_y', 'lap_u', 'lap_v']
        where each item is a float
        """

        mse = nn.MSELoss()

        # ----------- momentum equations' losses (interior points) ---------------------
        f_u, f_v, ((x_f2, y_f2), _, _, _, _), terms = self.model.pde_residual(torch.cat([self.x_f, self.y_f], dim=1))
        phys_loss = f_u.square().mean() + f_v.square().mean()
        r_point = (f_u.square() + f_v.square()).detach().reshape(-1)
        points = torch.cat([self.x_f.detach(), self.y_f.detach()], dim=1)

        # ----------- inlet BC's losses ----------------------------------------------
        _, (u_in_pred, v_in_pred, _), _ = self.model(torch.cat([self.x_in, self.y_in], dim=1), compute_gradients=False)
        U_max = self.model.U
        
        u_in_true, v_in_true = inlet_bc_u_v(self.x_in, self.y_in, self.radius_fn, U_max = U_max) 

        bc_in_loss = mse(u_in_pred.reshape(-1, 1), u_in_true) + mse(v_in_pred.reshape(-1, 1), v_in_true)

        # ------------ outlet BC: p=0 ------------------------------------------------
        _, (_, _, p_out_pred), d_out = self.model(torch.cat([self.x_out, self.y_out], dim=1), compute_gradients=True)
        p_out_true = outlet_bc_p(self.x_out)
        p_loss = mse(p_out_pred.reshape(-1, 1), p_out_true)
        outlet_grad_loss = mse(d_out["u_x"], torch.zeros_like(d_out["u_x"])) + mse(d_out["v_x"], torch.zeros_like(d_out["v_x"]))
        bc_out_loss = p_loss + outlet_grad_loss # if du/dx=dv/dx=0 

        # ------------- no-slip walls ----------------------------------------------------
        _, (u_w_pred, v_w_pred, _), d_wall = self.model(torch.cat([self.x_wall, self.y_wall], dim=1), compute_gradients=True)
        u_w_true, v_w_true = wall_bc_u_v(self.x_wall)
        bc_wall_loss = mse(u_w_pred.reshape(-1, 1), u_w_true) + mse(v_w_pred.reshape(-1, 1), v_w_true)
        err = (u_w_pred.reshape(-1, 1) - u_w_true).abs() + (v_w_pred.reshape(-1, 1) - v_w_true).abs()

        # ------------- zero normal pressure on walls ------------------------------------
        if bool(self.phys_config.get("no_wall_flux")):
            alpha_dp = float(self.phys_config.get("no_wall_flux_weight"))
            p_x_wall = d_wall["p_x"]
            p_y_wall = d_wall["p_y"]
            n_half = self.n_bc_wall // 2

            # Split + sort by x for stable normals evaluation
            x_top = self.x_wall[:n_half]
            x_bot = self.x_wall[n_half:]
            order_top = torch.argsort(x_top[:, 0])
            order_bot = torch.argsort(x_bot[:, 0])

            p_x_top = p_x_wall[:n_half][order_top]
            p_y_top = p_y_wall[:n_half][order_top]
            p_x_bot = p_x_wall[n_half:][order_bot]
            p_y_bot = p_y_wall[n_half:][order_bot]

            n_top = self.normal_top_fn(x_top[order_top])
            n_bot = self.normal_bot_fn(x_bot[order_bot])

            dpdn_top = p_x_top * n_top[:, 0:1] + p_y_top * n_top[:, 1:2]
            dpdn_bot = p_x_bot * n_bot[:, 0:1] + p_y_bot * n_bot[:, 1:2]
            dpdn = torch.cat([dpdn_top, dpdn_bot], dim=0)
            bc_wall_loss = bc_wall_loss + alpha_dp * mse(dpdn, torch.zeros_like(dpdn))

        bc_loss = bc_in_loss + bc_out_loss + self.w_walls * bc_wall_loss
        total_loss = self.w_phys * phys_loss + self.w_bc * bc_loss 

        logs = {
            "total": float(total_loss.detach()),
            "phys": float(phys_loss.detach()),
            "bc": float(bc_loss.detach()),
            "bc_in": float(bc_in_loss.detach()),
            "bc_out": float(bc_out_loss.detach()),
            "bc_wall": float(bc_wall_loss.detach()),
            **terms,
        }

        if return_pointwise:
            return total_loss, logs, points, r_point
        return total_loss, logs

    def train(self):
        """"
        trains the network
        return a history of various losses and momentum equation terms where each is a list of floats 
        of length equal to the number of logged iterations (Adam + LBFGS)
        """

        t0 = time.time()
        total_losses: list[float] = []
        bc_losses: list[float] = []
        ic_losses: list[float] = []
        momentum_losses: list[float] = []

        u_t: list[float] = []
        v_t: list[float] = []
        conv_u: list[float] = []
        conv_v: list[float] = []
        p_x: list[float] = []
        p_y: list[float] = []
        lap_u: list[float] = []
        lap_v: list[float] = []

        # Adam
        opt = torch.optim.Adam(self.model.parameters(), lr=self.adam_lr)
        points: Optional[torch.Tensor] = None
        r_point: Optional[torch.Tensor] = None

        for it in range(self.adam_itt):
            opt.zero_grad(set_to_none=True)

            if self.adaptive and it + 1 != self.adam_itt:
                loss, logs, points, r_point = self.loss_fn(return_pointwise=True, eval=False)
            elif self.adaptive and it + 1 == self.adam_itt:
                print("Training evaluation!")
                loss, logs, points, r_point = self.loss_fn(return_pointwise=True, eval=False)
            elif not self.adaptive and it + 1 != self.adam_itt:
                loss, logs = self.loss_fn(return_pointwise=False, eval=False)
            else:
                print("Training evaluation!")
                loss, logs = self.loss_fn(return_pointwise=False, eval=False)

            loss.backward()
            opt.step()

            if it % self.resample_every == 0 and it>0:
                if self.adaptive and it >= self.adaptive_start and points is not None and r_point is not None:
                    self.resample_points(adaptive=True, points=points, losses=r_point, itt=it)
                    print(f"\n[sampling] adaptive resampling started at it={self.adaptive_start}")
                else:
                    self.resample_points(adaptive=False, itt=it) 
                    print(f"\n[sampling] adaptive resampling starts at it={self.adaptive_start}")

            total_losses.append(loss.clone().detach().item())
            bc_losses.append(logs["bc"])
            momentum_losses.append(logs["phys"])

            conv_u.append(logs['conv_u'])
            conv_v.append(logs['conv_v'])
            p_x.append(logs['p_x'])
            p_y.append(logs['p_y'])
            lap_u.append(logs['lap_u'])
            lap_v.append(logs['lap_v'])

            if it % max(1, self.log_every) == 0:
                elapsed = time.time() - t0
                print(
                    f"\n[Adam] it={it:6d}/{self.adam_itt} "
                    f"loss={logs['total']:.3e} "
                    f"phys={logs['phys']:.3e} "
                    f"bc={logs['bc']:.3e} "
                    f"time={elapsed:.1f}s"
                )
                if "u_t" in logs:
                    print(
                        f"conv_u={logs['conv_u']:.3e} "
                        f"conv_v={logs['conv_v']:.3e} "
                        f"p_x={logs['p_x']:.3e} "
                        f"p_y={logs['p_y']:.3e} "
                        f"lap_u={logs['lap_u']:.3e} "
                        f"lap_v={logs['lap_v']:.3e}"
                    )  

        # LBFGS
        lbfgs_start = time.time()

        print("\nStarting LBFGS optimization...", self.lbfgs_max_iter)

        opt_lbfgs = torch.optim.LBFGS(self.model.parameters(), lr=self.lbfgs_lr, 
                                      line_search_fn='strong_wolfe', max_iter=self.lbfgs_max_iter
                                     , tolerance_grad=1e-15, tolerance_change=1e-15
                                    )

        last_logs: dict[str, Any] = {}
        last_loss: float = 0.0

        for it in range(self.lbfgs_itt):

            def closure():
                opt_lbfgs.zero_grad(set_to_none=True)
                loss, logs = self.loss_fn(return_pointwise=False)
                loss.backward()
                closure.last_logs = logs
                closure.last_loss = float(loss.item())
                return loss

            opt_lbfgs.step(closure)

            if it % max(self.log_every // 10, 1) == 0:
                elapsed = time.time() - t0
                print(
                    f"\n[LBFGS] it={it:6d}/{self.lbfgs_itt} "
                    f"loss={closure.last_logs.get('total'):.3e} "
                    f"phys={closure.last_logs.get('phys'):.3e} "
                    f"bc={closure.last_logs.get('bc'):.3e} "
                    f"time={elapsed:.1f}s"
                )
                print(
                    f"conv_u={closure.last_logs.get('conv_u'):.3e} "
                    f"conv_v={closure.last_logs.get('conv_v'):.3e} "
                    f"p_x={closure.last_logs.get('p_x'):.3e} "
                    f"p_y={closure.last_logs.get('p_y'):.3e} "
                    f"lap_u={closure.last_logs.get('lap_u'):.3e} "
                    f"lap_v={closure.last_logs.get('lap_v'):.3e}"
                    )  

                total_losses.append(closure.last_logs.get("total"))
                bc_losses.append(closure.last_logs.get("bc"))
                momentum_losses.append(closure.last_logs.get("phys"))

                conv_u.append(closure.last_logs['conv_u'])
                conv_v.append(closure.last_logs['conv_v'])
                p_x.append(closure.last_logs['p_x'])
                p_y.append(closure.last_logs['p_y'])
                lap_u.append(closure.last_logs['lap_u'])
                lap_v.append(closure.last_logs['lap_v'])

        t1 = time.time()
        print(f"\nTotal training time: {t1 - t0:.1f} s")
        print(f"Adam time: {lbfgs_start - t0:.1f} s")
        print(f"LBFGS time: {t1 - lbfgs_start:.1f} s")

        return (total_losses, bc_losses, momentum_losses), (conv_u, conv_v, p_x, p_y, lap_u, lap_v)

    def predict(
        self,
        x_raw: torch.Tensor,
        y_raw: torch.Tensor,
        t_raw: torch.Tensor,
        meshed: bool,
        chunk_t: Optional[int] = None,
    ):
        """
        the datapoints must be in meshed format, aka [ x[i],y[i],t[i] ] is a sample[i]
        that will get [ u[i], v[i], p[i] ] as an output

        returns      shape
        x_star       [nx*ny*nt, 1]
        y_star       [nx*ny*nt, 1]
        t_star       [nx*ny*nt, 1]
        u_pred       [nx*ny*nt, 1]
        v_pred       [nx*ny*nt, 1]
        p_pred       [nx*ny*nt, 1]
        """

        if meshed:
            assert x_raw.shape == y_raw.shape == t_raw.shape 
            x = self._as_leaf(x_raw)
            y = self._as_leaf(y_raw)
            t = self._as_leaf(t_raw)
        else:
            assert x_raw.ndim == 1 and y_raw.ndim == 1 and t_raw.ndim == 1 
            x, y, _ = mesh(x_raw, y_raw, t_raw, self.device)
            x = self._as_leaf(x)
            y = self._as_leaf(y)
            # t = self._as_leaf(t)
            #         
        (x_star, y_star), (u_pred, v_pred, p_pred), _ = self.model(torch.cat([x, y], dim=1), compute_gradients=False)

        return (x_star, y_star), u_pred, v_pred, p_pred


if __name__ == "__main__":

    config = load_config()
    torch.set_default_dtype(getattr(torch, str(config.get("ftype", "torch.float32")).split(".")[-1]))
    set_seed(int(config.get("seed", 42)))

    phys_config = config["experiments"][config.get("experiment")]

    # lb = phys_config["lb"]
    # ub = phys_config["ub"]

    # x_vec = torch.linspace(float(lb[0]), float(ub[0]), 128)
    # y_vec = torch.linspace(float(lb[1]), float(ub[1]), 64)
    # t_vec = torch.linspace(float(lb[2]), float(ub[2]), 64)

    geom_params = {
        "severity": float(phys_config["stenosis_severity"]),
        "x_center": float(phys_config["stenosis_center"]),
        "width": float(phys_config["width"]),
    }

    if not config.get("steady"):
        trainer = Trainer(geom_params=geom_params, config=config)
        print("Training starts now! [ PINN on Transient Navier Stokes ] ")
        history, terms = trainer.train()

    else:
        trainer = TrainerSteady(geom_params=geom_params, config=config)
        print("Training starts now! [ PINN on Steady Navier Stokes ] ")
        history, terms = trainer.train()

    # plot_losses(history[0], history[1], history[2], history[3])

    plot_losses_stacked(history, terms, itt = 50, steady = config.get("steady"))

    checkpoints = {
        "state_dict": trainer.model.state_dict(),
        # "lb": trainer.model.lb.detach().cpu(),
        # "ub": trainer.model.ub.detach().cpu(),
        # "spacial_unit": trainer.model.spacial_unit.detach().cpu(),
        "geom_params": geom_params,
        "U_max": phys_config.get("max_vel"),
        "experiment": trainer.config.get("experiment"),
    }
    
    if not config.get("test_run"):
       torch.save(checkpoints, "./prediction/pinn.pth")
       print("Model saved to ./prediction/pinn.pth")
    else: 
       torch.save(checkpoints, "./prediction/pinn_test_run.pth")
       print("Model saved to ./prediction/pinn_test_run.pth")