# Universal Differential Equation (UDE) Modeling of *C. freundii* Growth

A hybrid mechanistic–neural ordinary differential equation (ODE) prototype in Python (`NumPy`, `SciPy`, `PyTorch`, `pandas`) for modeling *Citrobacter freundii* growth dynamics, substrate consumption, and acid-related inhibition.

> **Status:** Active research prototype (`In Progress`). Built to explore automated mechanistic parameter initialization/fitting and residual neural network learning on experimental time-series data.

---

## Model Overview

The system tracks three state variables over time $t$:
* **$X(t)$**: Biomass concentration (`OD600`)
* **$S(t)$**: Substrate concentration (`N-acetyl-D-glucosamine`, mM)
* **$I(t)$**: Inhibitory metabolite / acid-load proxy ($\max(0, \text{pH}_0 - \text{pH}(t))$)

### Mechanistic Baseline (`mech_rhs`)
* **Substrate-limited & inhibited growth:** Monod substrate uptake ($S / (K_s + S)$) multiplied by an inhibition term ($1 / (1 + I / K_i)$) and an optional external perturbation factor ($1 / (1 + K_u u(t))$).
* **Coupled state rates:** Models net biomass change (growth minus decay), substrate depletion proportional to growth via yield $Y_{xs}$, and inhibitor proxy accumulation/decay.

### Hybrid UDE Residual (`ResidualMLP` + RK4)
* Combines the mechanistic baseline with a compact PyTorch `ResidualMLP` (`nn.Tanh` layers, normalized state inputs, zero-initialized output layer, and `L2` weight decay) trained via a differentiable 4th-order Runge-Kutta (`RK4`) rollout, then evaluated alongside `scipy.integrate.solve_ivp`.

---

## Automated Parameter Estimation

`estimate_and_fit_params` adapts to input time-series tables without hardcoding fitted parameter values:
1. **Empirical initialization:** Estimates initial guesses for growth rate (`r_max`), yield (`Y_xs`), half-saturation (`K_s`), and inhibitor proxy scaling (`a`) directly from observed log-biomass slopes, peak growth/consumption ratios, and $\Delta\text{pH}$ changes.
2. **Log-space bounded optimization:** Refines parameters in log-space using `scipy.optimize.least_squares` with variable-range normalization so `OD600`, substrate (`mM`), and $\Delta\text{pH}$ contribute on comparable scales.

---

## Results & Visualization

<img width="2284" height="1093" alt="Screenshot 2026-12-05 at 6 38 02 PM" src="https://github.com/user-attachments/assets/af03964f-e3f0-4d99-aa8a-afec9ed87025" />


* **Baseline vs. UDE comparison:** The script logs RMSEs for biomass (`X`), substrate (`S`), and inhibitor proxy (`I`) for both the mechanistic-only rollout and the hybrid UDE rollout.
* *(Optional—fill in once recorded)*: On `Cf_GlcNAc_M9-P32_tube.csv` (single replicate/compartment), mechanistic RMSEs were `X = ...`, `S = ...`, `I = ...`, and hybrid UDE RMSEs were `X = ...`, `S = ...`, `I = ...`.

---

## Limitations & Next Steps

* **Sample size & overfitting risk:** Fitting nonlinear ODE parameters and a neural residual to a single replicate with relatively few time points carries overfitting risk—especially if evaluated only on training points.
* **Proxy approximation:** Using $\text{pH}_0 - \text{pH}$ captures net acidification rather than specific inhibitory metabolites or buffer effects.
* **Planned validation:** Evaluate generalization on held-out biological replicates/conditions and out-of-sample time points before treating metrics as final benchmarks.

---

## Getting Started

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 final_ude.py
