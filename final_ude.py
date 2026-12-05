from typing import Optional, Sequence
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
import torch
import torch.nn as nn


class ResidualMLP(nn.Module):
    """
    Small neural network residual f_NN(X, S, I, u) -> [dX_nn, dS_nn, dI_nn].
    """

    def __init__(
        self,
        hidden_dim: int = 16,
        x_scale: float = 0.25,
        s_scale: float = 10.0,
        i_scale: float = 2.5,
        out_scale: float = 0.05,
    ) -> None:
        super().__init__()
        self.x_scale = max(float(x_scale), 1e-4)
        self.s_scale = max(float(s_scale), 1e-4)
        self.i_scale = max(float(i_scale), 1e-4)
        self.out_scale = float(out_scale)

        self.net = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 3),
        )

        # Start near zero residual so training begins near the fitted mechanistic model
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward_tensor(self, state_t: torch.Tensor, u_t: torch.Tensor) -> torch.Tensor:
        # state_t shape: (..., 3) -> [X, S, I]; u_t shape: (..., 1)
        X_norm = state_t[..., 0:1] / self.x_scale
        S_norm = state_t[..., 1:2] / self.s_scale
        I_norm = state_t[..., 2:3] / self.i_scale
        inp = torch.cat([X_norm, S_norm, I_norm, u_t], dim=-1)
        return self.out_scale * self.net(inp)

    def predict_numpy(self, state: Sequence[float], u: float = 0.0) -> list[float]:
        self.eval()
        with torch.no_grad():
            state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            u_t = torch.tensor([[float(u)]], dtype=torch.float32)
            out = self.forward_tensor(state_t, u_t).squeeze(0).numpy()
        return [float(out[0]), float(out[1]), float(out[2])]


def mech_rhs(
    t: float,
    state: Sequence[float],
    params: dict[str, float],
    u_fn=None,
) -> list[float]:
    """
    Mechanistic ODE right-hand side for state = [X, S, I].

    X: Biomass (OD600)
    S: Nutrient / GlcNAc (mM)
    I: Inhibitory metabolite proxy (pH_0 - pH, >= 0)
    u: External perturbation scalar (default 0.0 if u_fn is None)
    """
    X, S, I = state

    X_pos = max(X, 0.0)
    S_pos = max(S, 0.0)
    I_pos = max(I, 0.0)

    u = 0.0 if u_fn is None else float(u_fn(t))

    r_max = params["r_max"]
    K_s = params["K_s"]
    K_i = params["K_i"]
    K_u = params["K_u"]
    d_x = params["d_x"]
    Y_xs = params["Y_xs"]
    a = params["a"]
    k_d = params["k_d"]

    monod_nutrient_term = S_pos / (K_s + S_pos) if (K_s + S_pos) > 0 else 0.0
    inhibitor_brake = 1.0 / (1.0 + (I_pos / K_i))
    perturbation_brake = 1.0 / (1.0 + (K_u * u))

    gross_growth = r_max * monod_nutrient_term * inhibitor_brake * perturbation_brake * X_pos

    dX_dt = gross_growth - (d_x * X_pos)
    dS_dt = -(1.0 / Y_xs) * gross_growth
    dI_dt = (a * gross_growth) - (k_d * I_pos)

    return [dX_dt, dS_dt, dI_dt]


def zero_nn_residual(y, u):
    return [0.0, 0.0, 0.0]


def ude_rhs(t, y, p, nn_fn=zero_nn_residual, u_fn=None):
    base = np.asarray(mech_rhs(t, y, p, u_fn=u_fn), dtype=float)
    u_val = 0.0 if u_fn is None else float(u_fn(t))
    corr = np.asarray(nn_fn(y, u_val), dtype=float)
    return (base + corr).tolist()


def ude_rhs_with_nn(
    t: float,
    state: Sequence[float],
    params: dict[str, float],
    nn_model: Optional[ResidualMLP] = None,
    u_fn=None,
) -> list[float]:
    base = np.asarray(mech_rhs(t, state, params, u_fn=u_fn), dtype=float)
    if nn_model is None:
        return base.tolist()

    u_val = 0.0 if u_fn is None else float(u_fn(t))
    nn_corr = np.asarray(nn_model.predict_numpy(state, u=u_val), dtype=float)
    return (base + nn_corr).tolist()


def estimate_and_fit_params(
    df: pd.DataFrame,
    mech_rhs_fn,
    time_col: str = "Time (hours)",
    biomass_col: str = "Community OD (OD600)",
    substrate_col: str = "N-acetyl-D-glucosamine (mM)",
    ph_col: Optional[str] = None,
    fit: bool = True,
) -> tuple[dict[str, float], list[float], dict[str, np.ndarray]]:
    """
    Infers starting parameter values from `df` and optionally refines them
    via nonlinear least squares against observed trajectories.
    """
    cols = [time_col, biomass_col, substrate_col] + ([ph_col] if ph_col else [])
    sub = df.sort_values(time_col).dropna(subset=cols).copy()

    t_obs = sub[time_col].to_numpy(dtype=float)
    X_obs = sub[biomass_col].to_numpy(dtype=float)
    S_obs = sub[substrate_col].to_numpy(dtype=float)

    if ph_col is not None:
        ph_obs = sub[ph_col].to_numpy(dtype=float)
        I_obs = np.maximum(0.0, ph_obs[0] - ph_obs)
    else:
        I_obs = np.zeros_like(t_obs)

    # 1. Empirical initial guesses from data
    dt = np.diff(t_obs)
    valid_dt = dt > 1e-9
    x_safe = np.maximum(X_obs, 1e-8)
    if np.any(valid_dt):
        slopes = np.diff(np.log(x_safe))[valid_dt] / dt[valid_dt]
        r_max_guess = float(np.clip(np.max(slopes), 0.05, 3.0))
    else:
        r_max_guess = 0.5

    peak_idx = int(np.argmax(X_obs))
    ds_to_peak = float(S_obs[0] - S_obs[peak_idx])
    dx_to_peak = float(X_obs[peak_idx] - X_obs[0])
    if ds_to_peak > 1e-6 and dx_to_peak > 1e-6:
        yxs_guess = float(np.clip(dx_to_peak / ds_to_peak, 1e-4, 5.0))
    else:
        yxs_guess = 0.05

    ks_guess = float(np.clip(0.5 * S_obs[0], 1e-3, 100.0))

    dx_total = max(float(X_obs[-1] - X_obs[0]), 1e-4)
    di_total = max(float(I_obs[-1] - I_obs[0]), 0.0)
    a_guess = float(np.clip(di_total / dx_total, 1e-4, 5.0)) if ph_col else 0.05

    init_params = {
        "r_max": r_max_guess,
        "K_s": ks_guess,
        "K_i": 1.0,
        "K_u": 1.0,
        "d_x": 0.02,
        "Y_xs": yxs_guess,
        "a": a_guess,
        "k_d": 0.01,
    }
    y0 = [float(X_obs[0]), float(S_obs[0]), float(I_obs[0])]

    obs_data = {"t": t_obs, "X": X_obs, "S": S_obs, "I": I_obs}
    if not fit or len(t_obs) < 4:
        return init_params, y0, obs_data

    # 2. Refine parameters in log-space with bounds
    param_names = ["r_max", "K_s", "K_i", "K_u", "d_x", "Y_xs", "a", "k_d"]
    lower = np.array([1e-3, 1e-4, 1e-4, 1e-4, 1e-5, 1e-4, 1e-6, 1e-6])
    upper = np.array([5.0,  200.0, 200.0, 10.0, 1.0,  10.0,  10.0,  2.0])

    theta0 = np.clip(
        np.log(np.array([init_params[k] for k in param_names], dtype=float)),
        np.log(lower) + 1e-6,
        np.log(upper) - 1e-6,
    )

    x_scale = max(float(np.max(X_obs) - np.min(X_obs)), 1e-3)
    s_scale = max(float(np.max(S_obs) - np.min(S_obs)), 1e-3)
    i_scale = max(float(np.max(I_obs) - np.min(I_obs)), 1e-3)
    t_span = (float(t_obs[0]), float(t_obs[-1]))

    def res_fn(theta: np.ndarray) -> np.ndarray:
        p_dict = dict(zip(param_names, np.exp(theta)))
        p_dict["K_u"] = init_params["K_u"]

        sol = solve_ivp(
            fun=lambda t, y: mech_rhs_fn(t, y, p_dict, u_fn=lambda _t: 0.0),
            t_span=t_span,
            y0=y0,
            t_eval=t_obs,
            method="RK45",
            rtol=1e-6,
            atol=1e-8,
        )
        if not sol.success or sol.y.shape[1] != len(t_obs):
            n_blocks = 3 if ph_col else 2
            return np.full(n_blocks * len(t_obs), 1e3)

        X_pred, S_pred, I_pred = sol.y
        parts = [
            (X_pred - X_obs) / x_scale,
            (S_pred - S_obs) / s_scale,
        ]
        if ph_col is not None:
            parts.append((I_pred - I_obs) / i_scale)
        return np.concatenate(parts)

    opt = least_squares(res_fn, theta0, bounds=(np.log(lower), np.log(upper)), max_nfev=300)
    fitted = dict(zip(param_names, np.exp(opt.x)))
    fitted["K_u"] = init_params["K_u"]
    return fitted, y0, obs_data


def rk4_rollout_torch(
    t_eval: np.ndarray,
    y0: Sequence[float],
    params: dict[str, float],
    nn_model: ResidualMLP,
    u_val: float = 0.0,
) -> torch.Tensor:
    """
    Differentiable RK4 rollout in PyTorch evaluated at timestamps `t_eval`.
    Returns tensor of shape (len(t_eval), 3) for [X, S, I].
    """
    device = next(nn_model.parameters()).device
    y = torch.tensor(y0, dtype=torch.float32, device=device)

    r_max = float(params["r_max"])
    K_s = float(params["K_s"])
    K_i = float(params["K_i"])
    K_u = float(params["K_u"])
    d_x = float(params["d_x"])
    Y_xs = float(params["Y_xs"])
    a = float(params["a"])
    k_d = float(params["k_d"])
    u_t = torch.tensor([[float(u_val)]], dtype=torch.float32, device=device)

    def rhs_torch(state_vec: torch.Tensor) -> torch.Tensor:
        X_pos = torch.clamp(state_vec[0], min=0.0)
        S_pos = torch.clamp(state_vec[1], min=0.0)
        I_pos = torch.clamp(state_vec[2], min=0.0)

        monod = S_pos / (K_s + S_pos) if (K_s + S_pos) > 0.0 else torch.tensor(0.0, device=device)
        inh_brake = 1.0 / (1.0 + (I_pos / K_i))
        pert_brake = 1.0 / (1.0 + (K_u * u_val))
        gross_growth = r_max * monod * inh_brake * pert_brake * X_pos

        dX = gross_growth - (d_x * X_pos)
        dS = -(1.0 / Y_xs) * gross_growth
        dI = (a * gross_growth) - (k_d * I_pos)
        mech_vec = torch.stack([dX, dS, dI])

        nn_vec = nn_model.forward_tensor(state_vec.unsqueeze(0), u_t).squeeze(0)
        return mech_vec + nn_vec

    preds = [y]
    for idx in range(len(t_eval) - 1):
        dt = float(t_eval[idx + 1] - t_eval[idx])
        if dt <= 0.0:
            preds.append(y)
            continue

        n_steps = max(1, int(np.ceil(dt / 0.5)))
        h = dt / n_steps
        cur = y
        for _ in range(n_steps):
            k1 = rhs_torch(cur)
            k2 = rhs_torch(cur + 0.5 * h * k1)
            k3 = rhs_torch(cur + 0.5 * h * k2)
            k4 = rhs_torch(cur + h * k3)
            cur = cur + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        y = cur
        preds.append(y)

    return torch.stack(preds, dim=0)


def train_ude_residual(
    nn_model: ResidualMLP,
    fitted_params: dict[str, float],
    y0: Sequence[float],
    t_obs: np.ndarray,
    X_obs: np.ndarray,
    S_obs: np.ndarray,
    I_obs: Optional[np.ndarray] = None,
    epochs: int = 300,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
) -> ResidualMLP:
    optimizer = torch.optim.Adam(nn_model.parameters(), lr=lr, weight_decay=weight_decay)

    target_X = torch.tensor(X_obs, dtype=torch.float32)
    target_S = torch.tensor(S_obs, dtype=torch.float32)
    has_I = I_obs is not None and np.ptp(I_obs) > 1e-6
    target_I = torch.tensor(I_obs, dtype=torch.float32) if has_I else None

    x_norm = max(float(np.ptp(X_obs)), 1e-3)
    s_norm = max(float(np.ptp(S_obs)), 1e-3)
    i_norm = max(float(np.ptp(I_obs)), 1e-3) if has_I else 1.0

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        traj = rk4_rollout_torch(t_obs, y0, fitted_params, nn_model, u_val=0.0)

        loss_x = torch.mean(((traj[:, 0] - target_X) / x_norm) ** 2)
        loss_s = torch.mean(((traj[:, 1] - target_S) / s_norm) ** 2)
        loss = loss_x + loss_s

        if has_I and target_I is not None:
            loss_i = torch.mean(((traj[:, 2] - target_I) / i_norm) ** 2)
            loss = loss + loss_i

        loss.backward()
        optimizer.step()

        if epoch % 50 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{epochs} | Loss: {loss.item():.6f}")

    return nn_model


# --- Main Execution ---
df = pd.read_csv(
    "/Users/declannagel/Desktop/ResearchProjects/microbe/dataset/SMGDB00000031/Cf_GlcNAc_M9-P32_tube.csv"
)

if "Biological Replicate" in df.columns:
    df = df[df["Biological Replicate"] == df["Biological Replicate"].iloc[0]]
if "Compartment" in df.columns:
    df = df[df["Compartment"] == df["Compartment"].iloc[0]]

time_col = "Time (hours)"
biomass_col = "Community OD (OD600)"
substrate_col = "N-acetyl-D-glucosamine (mM)"
ph_col = "Community pH"  # set to None if a dataset doesn't have pH

# 1. Dynamically estimate & tune mechanistic parameters
fitted_params, y0, obs = estimate_and_fit_params(
    df=df,
    mech_rhs_fn=mech_rhs,
    time_col=time_col,
    biomass_col=biomass_col,
    substrate_col=substrate_col,
    ph_col=ph_col,
    fit=True,
)

t_obs, X_obs, S_obs, I_obs = obs["t"], obs["X"], obs["S"], obs["I"]
t_span = (float(t_obs[0]), float(t_obs[-1]))

print("Fitted mechanistic parameters:")
for k, v in fitted_params.items():
    print(f"  {k:6s} = {v:.6f}")

# 2. Mechanistic-only baseline rollout
sol_mech = solve_ivp(
    fun=lambda t, y: ude_rhs(t, y, fitted_params, nn_fn=zero_nn_residual, u_fn=lambda _t: 0.0),
    t_span=t_span,
    y0=y0,
    t_eval=t_obs,
    method="RK45",
)
X_mech, S_mech, I_mech = sol_mech.y

# 3. Train PyTorch residual MLP on top of mechanistic baseline
nn_model = ResidualMLP(
    hidden_dim=16,
    x_scale=max(float(np.max(X_obs)), 1e-3),
    s_scale=max(float(np.max(S_obs)), 1e-3),
    i_scale=max(float(np.max(I_obs)), 1e-3),
    out_scale=0.05,
)

nn_model = train_ude_residual(
    nn_model=nn_model,
    fitted_params=fitted_params,
    y0=y0,
    t_obs=t_obs,
    X_obs=X_obs,
    S_obs=S_obs,
    I_obs=I_obs,
    epochs=300,
    lr=1e-3,
    weight_decay=1e-3,
)

# 4. Evaluate trained UDE with solve_ivp
sol_ude = solve_ivp(
    fun=lambda t, y: ude_rhs_with_nn(t, y, fitted_params, nn_model=nn_model, u_fn=lambda _t: 0.0),
    t_span=t_span,
    y0=y0,
    t_eval=t_obs,
    method="RK45",
)
X_ude, S_ude, I_ude = sol_ude.y

print("\nMechanistic Baseline RMSEs:")
print(f"  Biomass (OD600) RMSE: {np.sqrt(np.mean((X_mech - X_obs) ** 2)):.5f}")
print(f"  Substrate (mM)  RMSE: {np.sqrt(np.mean((S_mech - S_obs) ** 2)):.5f}")
print(f"  Inhibitor proxy RMSE: {np.sqrt(np.mean((I_mech - I_obs) ** 2)):.5f}")

print("\nHybrid UDE RMSEs:")
print(f"  Biomass (OD600) RMSE: {np.sqrt(np.mean((X_ude - X_obs) ** 2)):.5f}")
print(f"  Substrate (mM)  RMSE: {np.sqrt(np.mean((S_ude - S_obs) ** 2)):.5f}")
print(f"  Inhibitor proxy RMSE: {np.sqrt(np.mean((I_ude - I_obs) ** 2)):.5f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].scatter(t_obs, X_obs, color="tab:blue", label="Observed X")
axes[0].plot(sol_mech.t, X_mech, color="tab:blue", linestyle="--", label="Mech X")
axes[0].plot(sol_ude.t, X_ude, color="tab:green", linestyle="-", label="UDE X")
axes[0].set_title("Biomass (OD600)")
axes[0].set_xlabel("Time (hours)")
axes[0].set_ylabel("OD600")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].scatter(t_obs, S_obs, color="tab:red", label="Observed S")
axes[1].plot(sol_mech.t, S_mech, color="tab:red", linestyle="--", label="Mech S")
axes[1].plot(sol_ude.t, S_ude, color="tab:green", linestyle="-", label="UDE S")
axes[1].set_title("Nutrient / Substrate (mM)")
axes[1].set_xlabel("Time (hours)")
axes[1].set_ylabel("Concentration (mM)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

axes[2].scatter(t_obs, I_obs, color="tab:purple", label="Observed I (pH0 - pH)")
axes[2].plot(sol_mech.t, I_mech, color="tab:purple", linestyle="--", label="Mech I")
axes[2].plot(sol_ude.t, I_ude, color="tab:green", linestyle="-", label="UDE I")
axes[2].set_title("Inhibitory Metabolite Proxy (ΔpH)")
axes[2].set_xlabel("Time (hours)")
axes[2].set_ylabel("pH0 - pH")
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()