"""Unscented Kalman filter / smoother layer over the deterministic mrzecest estimator.

Phase 1 (MRZ-only):
    - Reuses the deterministic forward operator (``ec_est_yaml`` with
      ``return_components=True``) as the source of the exogenous drivers
      ``q`` (modified NDO) and ``z_sum`` (lagged tidal design), and the
      deterministic transport ``g`` / EC as an initial condition and fallback.
    - Estimates a low-dimensional latent state online in **log-observation space**:

          x = [log_g, b_y]

      where ``g`` is the Denton g-model transport and ``b_y`` is a slowly
      mean-reverting (OU / AR(1)) additive bias in the log-EC-ratio space that
      absorbs structural error ("smart persistence").
    - Observation model (log space):

          y = ln((EC - sb) / (so - sb)) = b0 + b1 * g**npow + W(g) * z_sum + b_y

      which is exactly the deterministic kernel exponent (see
      ``mrzecest.ec_boundary.ec_kernel``) plus the bias state.

The filter is a plain-numpy additive-noise UKF (Van der Merwe scaled sigma
points) with an unscented Rauch-Tung-Striebel (URTS) smoother for imputation.

No numba / filterpy dependency. Kernel and g-model *parameters* are held fixed
at their fitted values (read from the model YAML); only the states are estimated.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mrzecest.ec_boundary import ec_est_yaml
from mrzecest.fitting_util import read_model_yaml

__all__ = [
    "ModelParams",
    "FilterConfig",
    "compute_drivers",
    "run_smoother",
    "filter_loglik",
    "held_out_loglik",
    "make_gap_mask",
    "gap_metrics",
]


# --------------------------------------------------------------------------- #
# Model parameters (fixed, from the fitted model YAML)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelParams:
    """Fixed kernel + g-model parameters needed by the filter."""

    so: float
    sb: float
    beta0: float
    beta1: float
    npow: float
    g_thr_tide: float
    width_tide: float
    div2dt: float  # 2 * beta / dt_sec  (g-model Crank-Nicolson constant)
    dt_sec: float
    g0: float  # deterministic g-model initial condition (see ec_boundary.gcalc)

    @classmethod
    def from_yaml(cls, model_yaml: str, dt_sec: float) -> "ModelParams":
        m = read_model_yaml(model_yaml)
        if m["tide_model"] != "gate":
            raise NotImplementedError(
                f"ec_filter supports only tide_model='gate'; {model_yaml} uses {m['tide_model']!r}"
            )
        g_thr_tide = float(m["g_thr_tide"])
        width_tide = max(1e-6, float(m["width_frac_tide"]) * g_thr_tide)
        beta = 10.0 ** float(m["beta_log10"])
        return cls(
            so=float(m["so"]),
            sb=float(m["sb"]),
            beta0=float(m["b0"]),
            beta1=float(m["b1"]),
            npow=float(m["npow"]),
            g_thr_tide=g_thr_tide,
            width_tide=width_tide,
            div2dt=2.0 * beta / float(dt_sec),
            dt_sec=float(dt_sec),
            g0=float(m["g0"]),
        )


# --------------------------------------------------------------------------- #
# Filter configuration (tunable knobs)
# --------------------------------------------------------------------------- #
@dataclass
class FilterConfig:
    """Tunable filter/smoother settings (phase 1: constant R).

    The single latent bias state ``b`` is routed by ``bias_mode``:

    - ``"obs"`` (phase 1a): ``b`` is an additive **observation** bias ``b_y`` in
      log-EC-ratio space, ``y = h(g) + b_y``. Units: dimensionless (log-ratio).
    - ``"flow"`` (phase 1b): ``b`` is an additive **flow** bias ``b_q`` in cfs on
      the modified NDO driving the g-model, so ``g`` itself moves; ``y = h(g)``
      (no output offset). Units: cfs.
    - ``"gstate"``: ``b`` is a **transport-state** deviation ``b_g`` (log-g units)
      on top of the deterministic backbone: ``g_eff = g_det * exp(b_g)``, observed
      through the full kernel (so it moves the tidal gate ``W(g)``). ``b_g`` is a
      fed-forward OU state; ``y = h(g_eff)`` (no output offset). The transport
      slot ``state[0]`` is inert in this mode. Units: dimensionless (log-g).
    - ``"eps"``: ``b`` is an additive OU **forcing** ``eps`` on the g-model
      derivative -- ``dg/dt = g(q-g)/beta + eps`` -- integrated by the g-model
      each step (``g += eps*dt_days``). Because it passes through the integrator
      it can *reshape* the transport trajectory (unlike ``gstate``), and unlike
      ``flow`` it is not multiplied by ``g`` (stays effective at low g). The
      transport ``state[0]`` propagates; ``y = h(g)`` (no output offset).
      Units: cfs/day.

    The OU knobs ``tau_b_days`` / ``sigma_b`` / ``init_b_std`` apply to whichever
    mode is active (units follow the mode: log-ratio for ``"obs"``, cfs for
    ``"flow"``, log-g for ``"gstate"``, cfs/day for ``"eps"``).
    """

    # Which bias state to estimate (see class docstring).
    bias_mode: str = "obs"       # {"obs", "flow", "gstate", "eps"}
    # g-model process noise: per-day std of log(g) random walk (model error).
    # Set 0.0 to hold g exactly on the deterministic trajectory.
    q_logg_per_day: float = 0.05
    # Latent bias b as an Ornstein-Uhlenbeck / AR(1) process. Units follow mode:
    # log-EC-ratio for bias_mode="obs", cfs for bias_mode="flow".
    tau_b_days: float = 3.0      # mean-reversion timescale
    sigma_b: float = 0.15        # stationary std
    init_b_std: float = 0.15     # initial std
    # Constant observation noise std in log-EC-ratio (y) space.
    r_std: float = 0.05
    # Initial transport-state uncertainty.
    init_logg_std: float = 0.10
    # Unscented transform parameters (n = 2; kappa chosen so n + kappa = 3).
    alpha: float = 1.0
    beta_ut: float = 2.0
    kappa: float = 1.0
    # Numerical jitter added to covariances before factorization / inversion.
    jitter: float = 1e-9

    def __post_init__(self):
        if self.bias_mode not in ("obs", "flow", "gstate", "eps"):
            raise ValueError(
                f"bias_mode must be 'obs', 'flow', 'gstate', or 'eps', got {self.bias_mode!r}"
            )


# --------------------------------------------------------------------------- #
# Elementwise kernel pieces (single source shared by sigma points + rebuild)
# --------------------------------------------------------------------------- #
def _tide_gate(g: np.ndarray, g_thr_tide: float, width_tide: float) -> np.ndarray:
    """Bounded logistic gate W(g) in [0, 1] (numerically stable)."""
    x = (np.asarray(g, dtype=float) - g_thr_tide) / width_tide
    out = np.empty_like(x)
    pos = x >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _obs_log_ratio(g: np.ndarray, z_sum: float, p: ModelParams) -> np.ndarray:
    """Deterministic kernel exponent y0(g) = b0 + b1 g**npow + W(g) z_sum.

    Works on scalars or arrays. This mirrors ``ec_boundary.ec_kernel`` exactly
    (minus the exp/affine EC mapping and the bias state).
    """
    g = np.asarray(g, dtype=float)
    gate = _tide_gate(g, p.g_thr_tide, p.width_tide)
    return p.beta0 + p.beta1 * np.power(g, p.npow) + gate * z_sum


def _ec_from_y(y: np.ndarray, p: ModelParams) -> np.ndarray:
    """Map log-ratio y back to EC: EC = exp(y) (so - sb) + sb."""
    return np.exp(np.asarray(y, dtype=float)) * (p.so - p.sb) + p.sb


def _ec_to_y(ec: np.ndarray, p: ModelParams) -> np.ndarray:
    """Map EC observation to log-ratio y, clipping the ratio into (0, 1)."""
    frac = (np.asarray(ec, dtype=float) - p.sb) / (p.so - p.sb)
    frac = np.clip(frac, 1e-6, 1.0 - 1e-6)
    return np.log(frac)


def _g_step(g_prev: float, q_prev: float, q_cur: float, div2dt: float) -> float:
    """Single Crank-Nicolson g-model step (mirrors ``ec_boundary.g_kernel``).

    Solved in log-space (u = log(g)) via Newton's method: g = exp(u) is
    positive by construction for any real u, so this never needs a
    discriminant guard, and matches the true continuous dynamics (g=0 is a
    stable equilibrium when q<0, so g never actually crosses zero). See
    ``ec_boundary.g_kernel`` for the full derivation. ``g_prev`` is always
    positive here since the filter state carries log(g), not g.
    """
    a = 1.0 / div2dt  # = dt / (2*beta)
    u = np.log(g_prev)
    c = u + a * (q_prev - g_prev + q_cur)
    x = u
    for _ in range(50):
        ex = np.exp(x)
        fx = x - c + a * ex
        dx = fx / (1.0 + a * ex)
        x -= dx
        if abs(dx) < 1e-12:
            break
    return np.exp(x)


# --------------------------------------------------------------------------- #
# Drivers: reuse the deterministic operator (no logic duplication)
# --------------------------------------------------------------------------- #
def compute_drivers(
    ndo: pd.Series,
    elev: pd.Series,
    model_yaml: str,
    start=None,
    end=None,
) -> tuple[pd.DataFrame, ModelParams]:
    """Compute exogenous drivers and fixed model params for the filter.

    Returns
    -------
    drivers : pandas.DataFrame
        Indexed by the evaluation timestamps, with columns:
        ``q`` (modified NDO forcing), ``z_sum`` (lagged tidal design),
        ``g_det`` (deterministic transport), ``ec_det`` (deterministic EC).
    params : ModelParams
        Fixed kernel/g-model parameters (with dt inferred from the index).
    """
    ec_det, comp = ec_est_yaml(
        ndo, elev, model_yaml, start=start, end=end, return_components=True
    )
    idx = comp.index
    dt_sec = float(pd.Timedelta(idx.freq or idx.to_series().diff().iloc[1]).total_seconds())
    drivers = pd.DataFrame(
        {
            "q": comp["q"].to_numpy(dtype=float),
            "z_sum": comp["z_sum"].to_numpy(dtype=float),
            "g_det": comp["g"].to_numpy(dtype=float),
            "ec_det": ec_det.to_numpy(dtype=float),
        },
        index=idx,
    )
    params = ModelParams.from_yaml(model_yaml, dt_sec=dt_sec)
    return drivers, params


# --------------------------------------------------------------------------- #
# Unscented transform helpers (n = 2)
# --------------------------------------------------------------------------- #
def _ut_weights(n: int, cfg: FilterConfig) -> tuple[np.ndarray, np.ndarray, float]:
    lam = cfg.alpha ** 2 * (n + cfg.kappa) - n
    c = n + lam
    wm = np.full(2 * n + 1, 1.0 / (2.0 * c))
    wc = np.full(2 * n + 1, 1.0 / (2.0 * c))
    wm[0] = lam / c
    wc[0] = lam / c + (1.0 - cfg.alpha ** 2 + cfg.beta_ut)
    return wm, wc, c


def _sigma_points(m: np.ndarray, P: np.ndarray, c: float, jitter: float) -> np.ndarray:
    n = m.shape[0]
    L = np.linalg.cholesky(c * P + jitter * np.eye(n))
    sig = np.empty((2 * n + 1, n))
    sig[0] = m
    for i in range(n):
        sig[1 + i] = m + L[:, i]
        sig[1 + n + i] = m - L[:, i]
    return sig


# --------------------------------------------------------------------------- #
# Forward UKF + URTS smoother
# --------------------------------------------------------------------------- #
def run_smoother(
    ndo: pd.Series,
    elev: pd.Series,
    model_yaml: str,
    ec_obs: pd.Series,
    cfg: FilterConfig | None = None,
    start=None,
    end=None,
) -> pd.DataFrame:
    """Run the UKF forward filter + URTS smoother to impute/denoise MRZ EC.

    Parameters
    ----------
    ndo, elev : pandas.Series
        Deterministic drivers (see ``mrzecest.ec_boundary``). ``elev`` must be
        padded (>= 9 days each side) to support filtering.
    model_yaml : str
        Path to the fitted model YAML (parameters held fixed).
    ec_obs : pandas.Series
        Observed Martinez EC (uS/cm). Missing samples (gaps to impute) are
        indicated by NaN or simply by absence from the index; both are honored.
    cfg : FilterConfig, optional
        Filter tuning. Defaults to :class:`FilterConfig`.
    start, end : optional
        Evaluation window (passed through to the deterministic operator).

    Returns
    -------
    pandas.DataFrame
        Indexed by evaluation timestamps with columns:
        ``ec_obs`` (assimilated, NaN where absent), ``ec_det`` (deterministic),
        ``ec_filt`` / ``ec_smooth`` (filtered / smoothed EC),
        ``ec_lo`` / ``ec_hi`` (95% smoothed band),
        ``g_filt`` / ``g_smooth``, ``b_filt`` / ``b_smooth`` (bias state, units
        per ``bias_mode``), ``b_sd_smooth`` (posterior std of ``b_smooth``).
    """
    cfg = cfg or FilterConfig()
    drivers, p = compute_drivers(ndo, elev, model_yaml, start=start, end=end)
    idx = drivers.index
    N = len(idx)
    q = drivers["q"].to_numpy()
    z = drivers["z_sum"].to_numpy()
    g_det = drivers["g_det"].to_numpy()

    # Observations aligned to the eval index -> y space with a validity mask.
    obs = ec_obs.reindex(idx)
    y_obs = _ec_to_y(obs.to_numpy(dtype=float), p)
    has_obs = np.isfinite(obs.to_numpy(dtype=float))

    # --- mode flags & deterministic backbone ---
    flow_mode = cfg.bias_mode == "flow"
    gstate_mode = cfg.bias_mode == "gstate"
    eps_mode = cfg.bias_mode == "eps"
    logg_det = np.log(np.maximum(g_det, 1.0))  # gstate backbone: log(g_det)

    # --- discrete-time noise / dynamics constants ---
    dt_days = p.dt_sec / 86400.0
    # gstate carries the correction entirely in the OU deviation b_g, so the
    # transport slot state[0] is inert (no random-walk process noise).
    var_logg = 0.0 if gstate_mode else (cfg.q_logg_per_day ** 2) * dt_days
    phi = float(np.exp(-p.dt_sec / (cfg.tau_b_days * 86400.0)))
    var_b = cfg.sigma_b ** 2 * (1.0 - phi ** 2)
    Q = np.diag([var_logg, var_b])
    R = cfg.r_std ** 2

    n = 2
    wm, wc, c = _ut_weights(n, cfg)

    # --- storage for the backward smoother ---
    m_filt = np.zeros((N, n))
    P_filt = np.zeros((N, n, n))
    m_pred = np.zeros((N, n))
    P_pred = np.zeros((N, n, n))
    D_cross = np.zeros((N, n, n))  # Cov(x_{k-1|k-1}, x_{k|k-1})

    def h_sigma(sig: np.ndarray, k: int) -> np.ndarray:
        if gstate_mode:
            # transport-state deviation: g_eff = g_det * exp(b_g), through kernel.
            g = np.exp(logg_det[k] + sig[:, 1])
            return _obs_log_ratio(g, z[k], p)
        g = np.exp(sig[:, 0])
        y = _obs_log_ratio(g, z[k], p)
        # obs mode: additive log-EC-ratio bias; flow/eps: no output offset
        # (the bias acts on g via the dynamics instead).
        return y if (flow_mode or eps_mode) else y + sig[:, 1]

    # --- initial state ---
    # NOTE: the deterministic g_kernel's first integrated step is seeded from
    # g0 (the fitted model-yaml initial condition), not from q[0]/ndo[0]. We
    # seed the filter's transport state with p.g0 so the propagated trajectory
    # matches the deterministic g-model exactly.
    if gstate_mode:
        m = np.array([0.0, 0.0])  # state[0] inert; b_g starts at 0
        P = np.diag([cfg.jitter, cfg.init_b_std ** 2])
    else:
        m = np.array([np.log(max(p.g0, 1.0)), 0.0])
        P = np.diag([cfg.init_logg_std ** 2, cfg.init_b_std ** 2])
    if has_obs[0]:
        m, P, _, _ = _update(m, P, y_obs[0], 0, h_sigma, wm, wc, c, R, cfg.jitter)
    m_filt[0], P_filt[0] = m, P
    m_pred[0], P_pred[0] = m, P

    # --- forward pass ---
    for k in range(1, N):
        # predict k-1 -> k
        sig = _sigma_points(m_filt[k - 1], P_filt[k - 1], c, cfg.jitter)
        fsig = np.empty_like(sig)
        for j in range(sig.shape[0]):
            if gstate_mode:
                fsig[j, 0] = 0.0                 # inert transport slot
                fsig[j, 1] = phi * sig[j, 1]     # OU deviation b_g (fed forward)
            else:
                g_prev = np.exp(sig[j, 0])
                # flow mode: the bias state offsets the modified NDO driving g.
                bq = sig[j, 1] if flow_mode else 0.0
                g_new = _g_step(g_prev, q[k - 1] + bq, q[k] + bq, p.div2dt)
                if eps_mode:
                    # additive OU forcing on the derivative: dg/dt = ... + eps,
                    # integrated over the step (eps in cfs/day).
                    g_new = g_new + sig[j, 1] * dt_days
                fsig[j, 0] = np.log(max(g_new, 1e-6))
                fsig[j, 1] = phi * sig[j, 1]
        mp = wm @ fsig
        dp = fsig - mp
        Pp = (wc[:, None, None] * dp[:, :, None] * dp[:, None, :]).sum(axis=0) + Q
        d0 = sig - m_filt[k - 1]
        Dk = (wc[:, None, None] * d0[:, :, None] * dp[:, None, :]).sum(axis=0)
        m_pred[k], P_pred[k], D_cross[k] = mp, Pp, Dk

        # update with observation (if present)
        if has_obs[k]:
            m, P, _, _ = _update(mp, Pp, y_obs[k], k, h_sigma, wm, wc, c, R, cfg.jitter)
        else:
            m, P = mp, Pp
        m_filt[k], P_filt[k] = m, P

    # --- backward URTS smoother ---
    m_smooth = m_filt.copy()
    P_smooth = P_filt.copy()
    for k in range(N - 2, -1, -1):
        Pp = P_pred[k + 1] + cfg.jitter * np.eye(n)
        G = D_cross[k + 1] @ np.linalg.inv(Pp)
        m_smooth[k] = m_filt[k] + G @ (m_smooth[k + 1] - m_pred[k + 1])
        P_smooth[k] = P_filt[k] + G @ (P_smooth[k + 1] - P_pred[k + 1]) @ G.T

    # --- reconstruct EC (with 95% band via unscented transform of the state) ---
    no_out_bias = flow_mode or eps_mode
    ec_filt, _ = _reconstruct_ec(
        m_filt, P_filt, z, p, wm, wc, c, cfg.jitter, no_out_bias, gstate_mode, logg_det
    )
    ec_smooth, ec_band = _reconstruct_ec(
        m_smooth, P_smooth, z, p, wm, wc, c, cfg.jitter, no_out_bias, gstate_mode, logg_det
    )

    # Transport estimate: gstate carries it as g_det*exp(b_g); else it's state[0].
    if gstate_mode:
        g_filt_out = g_det * np.exp(m_filt[:, 1])
        g_smooth_out = g_det * np.exp(m_smooth[:, 1])
    else:
        g_filt_out = np.exp(m_filt[:, 0])
        g_smooth_out = np.exp(m_smooth[:, 0])

    out = pd.DataFrame(
        {
            "ec_obs": obs.to_numpy(dtype=float),
            "ec_det": drivers["ec_det"].to_numpy(),
            "ec_filt": ec_filt,
            "ec_smooth": ec_smooth,
            "ec_lo": ec_band[:, 0],
            "ec_hi": ec_band[:, 1],
            "g_filt": g_filt_out,
            "g_smooth": g_smooth_out,
            # Bias state: log-EC-ratio (obs), cfs NDO offset (flow), log-g
            # transport deviation (gstate), or cfs/day derivative forcing (eps).
            "b_filt": m_filt[:, 1],
            "b_smooth": m_smooth[:, 1],
            "b_sd_smooth": np.sqrt(np.maximum(P_smooth[:, 1, 1], 0.0)),
        },
        index=idx,
    )
    out.attrs["bias_mode"] = cfg.bias_mode
    return out


def filter_loglik(
    drivers: pd.DataFrame,
    params: ModelParams,
    ec_obs: pd.Series,
    cfg: FilterConfig,
) -> float:
    """Forward-only UKF innovation (marginal) log-likelihood.

    Runs the identical forward predict/update recursion as :func:`run_smoother`
    (any ``bias_mode``) but skips the URTS backward pass and EC reconstruction
    -- both unnecessary for likelihood evaluation and roughly half the cost --
    and takes precomputed ``drivers``/``params`` (see :func:`compute_drivers`)
    so the deterministic operator is not re-run for every hyperparameter trial
    in a grid/optimizer scan over ``cfg`` (e.g. ``tau_b_days`` x ``sigma_b``).

    Parameters
    ----------
    drivers, params : as returned by :func:`compute_drivers` (computed once,
        shared across all ``cfg`` trials over the same window/drivers).
    ec_obs : pandas.Series
        Observed EC (uS/cm), reindexed onto ``drivers.index``; NaN/missing
        samples are simply skipped (contribute no likelihood term).
    cfg : FilterConfig
        Hyperparameters under test (``bias_mode``, ``tau_b_days``,
        ``sigma_b``, ``q_logg_per_day``, ``r_std``, ...).

    Returns
    -------
    float
        Total marginal log-likelihood ``sum_k log N(y_k; yhat_k, S_k)`` over
        steps with a finite observation (innovation form: ``yhat_k``/``S_k``
        are the UKF's one-step-ahead predictive observation mean/variance).
        ``nan`` if no observations fall in the window.
    """
    idx = drivers.index
    N = len(idx)
    q = drivers["q"].to_numpy()
    z = drivers["z_sum"].to_numpy()
    g_det = drivers["g_det"].to_numpy()

    obs = ec_obs.reindex(idx)
    y_obs = _ec_to_y(obs.to_numpy(dtype=float), params)
    has_obs = np.isfinite(obs.to_numpy(dtype=float))

    flow_mode = cfg.bias_mode == "flow"
    gstate_mode = cfg.bias_mode == "gstate"
    eps_mode = cfg.bias_mode == "eps"
    logg_det = np.log(np.maximum(g_det, 1.0))

    dt_days = params.dt_sec / 86400.0
    var_logg = 0.0 if gstate_mode else (cfg.q_logg_per_day ** 2) * dt_days
    phi = float(np.exp(-params.dt_sec / (cfg.tau_b_days * 86400.0)))
    var_b = cfg.sigma_b ** 2 * (1.0 - phi ** 2)
    Q = np.diag([var_logg, var_b])
    R = cfg.r_std ** 2

    n = 2
    wm, wc, c = _ut_weights(n, cfg)

    def h_sigma(sig: np.ndarray, k: int) -> np.ndarray:
        if gstate_mode:
            g = np.exp(logg_det[k] + sig[:, 1])
            return _obs_log_ratio(g, z[k], params)
        g = np.exp(sig[:, 0])
        y = _obs_log_ratio(g, z[k], params)
        return y if (flow_mode or eps_mode) else y + sig[:, 1]

    if gstate_mode:
        m = np.array([0.0, 0.0])
        P = np.diag([cfg.jitter, cfg.init_b_std ** 2])
    else:
        m = np.array([np.log(max(params.g0, 1.0)), 0.0])
        P = np.diag([cfg.init_logg_std ** 2, cfg.init_b_std ** 2])

    ll = 0.0
    n_obs = 0
    if has_obs[0]:
        m, P, innov, S = _update(m, P, y_obs[0], 0, h_sigma, wm, wc, c, R, cfg.jitter)
        ll += -0.5 * (np.log(2.0 * np.pi * S) + innov * innov / S)
        n_obs += 1

    for k in range(1, N):
        sig = _sigma_points(m, P, c, cfg.jitter)
        fsig = np.empty_like(sig)
        for j in range(sig.shape[0]):
            if gstate_mode:
                fsig[j, 0] = 0.0
                fsig[j, 1] = phi * sig[j, 1]
            else:
                g_prev = np.exp(sig[j, 0])
                bq = sig[j, 1] if flow_mode else 0.0
                g_new = _g_step(g_prev, q[k - 1] + bq, q[k] + bq, params.div2dt)
                if eps_mode:
                    g_new = g_new + sig[j, 1] * dt_days
                fsig[j, 0] = np.log(max(g_new, 1e-6))
                fsig[j, 1] = phi * sig[j, 1]
        mp = wm @ fsig
        dp = fsig - mp
        Pp = (wc[:, None, None] * dp[:, :, None] * dp[:, None, :]).sum(axis=0) + Q

        if has_obs[k]:
            m, P, innov, S = _update(mp, Pp, y_obs[k], k, h_sigma, wm, wc, c, R, cfg.jitter)
            ll += -0.5 * (np.log(2.0 * np.pi * S) + innov * innov / S)
            n_obs += 1
        else:
            m, P = mp, Pp

    return float(ll) if n_obs > 0 else float("nan")


def _update(m, P, y, k, h_sigma, wm, wc, c, R, jitter):
    """Scalar-measurement unscented update.

    Returns ``(m_new, P_new, innov, S)`` where ``innov = y - y_mean`` is the
    prediction residual and ``S`` (= ``Pyy``) is the innovation variance --
    together these give the innovation-form marginal log-likelihood
    contribution ``-0.5 * (log(2*pi*S) + innov**2 / S)`` of this observation,
    used by :func:`filter_loglik`.
    """
    n = m.shape[0]
    sig = _sigma_points(m, P, c, jitter)
    ysig = h_sigma(sig, k)
    y_mean = wm @ ysig
    dy = ysig - y_mean
    Pyy = float((wc * dy * dy).sum() + R)
    dx = sig - m
    Pxy = (wc[:, None] * dx * dy[:, None]).sum(axis=0)  # (n,)
    K = Pxy / Pyy
    m_new = m + K * (y - y_mean)
    P_new = P - np.outer(K, K) * Pyy
    return m_new, P_new, float(y - y_mean), Pyy


def held_out_loglik(
    drivers: pd.DataFrame,
    params: ModelParams,
    ec_obs: pd.Series,
    cfg: FilterConfig,
    gaps: list[tuple[str, int]],
    seed: int = 0,
    edge_pad: str = "3D",
    min_spacing: str = "0D",
    return_diag: bool = False,
):
    """Cross-validated (held-out) smoothed predictive log-likelihood.

    :func:`filter_loglik` scores every real observation against the forward
    filter's one-step-ahead prediction *before* assimilating it -- a
    legitimate full-data marginal likelihood, but one that rewards a bias
    state flexible enough to track the data almost pointwise (arbitrarily
    short ``tau_b_days`` / large ``sigma_b``), even though such a state has
    no memory and could not bridge an actual gap. That criterion answers "how
    well does the filter track observations it's allowed to see immediately",
    not "how good is this at gap-filling" -- which is what the synthetic-gap
    experiments elsewhere in the notebook actually measure (via RMSE).

    This function punches synthetic gaps (:func:`make_gap_mask`), withholds
    them from assimilation *entirely* (no update step at those indices --
    exactly as in the synthetic-gap experiments, so no leakage of the answer
    into the state used to predict it), runs the **full forward + backward
    URTS smoother** (gap-bridging is inherently acausal -- it uses
    observations from both sides of a gap -- so the cheap forward-only path
    used by :func:`filter_loglik` would test the wrong thing here), and scores
    the *smoothed* predictive distribution at the held-out points against
    their true (withheld) values. This gives a log-likelihood-unit measure of
    gap-bridging skill, directly comparable to the RMSE-based synthetic-gap
    experiments, instead of the full-data forward marginal likelihood.

    More expensive than :func:`filter_loglik` (needs the backward pass). If
    ``gaps``/``min_spacing`` are chosen so that a single draw already places
    many (e.g. dozens of) gaps of varying length, each separated from every
    other gap by more than ``min_spacing``, one ``seed`` is enough to get a
    stable, roughly-independent-samples estimate in a single pass -- no need
    to average over multiple seeds. With few/close-together gaps, prefer
    averaging over a few seeds instead.

    Parameters
    ----------
    drivers, params : as returned by :func:`compute_drivers`.
    ec_obs : pandas.Series
        The *true* observed EC (uS/cm); gaps are punched into a masked copy
        for assimilation, but scoring uses the true values at those points.
    cfg : FilterConfig
        Hyperparameters under test.
    gaps : list of (length, count)
        Passed through to :func:`make_gap_mask`.
    seed, edge_pad, min_spacing :
        Passed through to :func:`make_gap_mask`.
    return_diag : bool
        If True, also return a dict with EC-space point-accuracy diagnostics
        (``n``, ``rmse``, ``rmse_det``) computed on the SAME held-out points
        from the smoothed states already built here -- no extra smoother run.
        Useful to check whether the log-likelihood ranking of a hyperparameter
        agrees with its RMSE ranking (they can disagree: a wide, well-
        calibrated predictive variance can win on log-likelihood by absorbing
        a few bad points cheaply, without actually improving point accuracy).

    Returns
    -------
    float, or (float, dict) if ``return_diag``
        Sum of ``log N(y_true_k; y_smooth_k, S_smooth_k)`` over held-out
        steps with real ground truth to score against. ``nan`` if none.
    """
    idx = drivers.index
    N = len(idx)
    q = drivers["q"].to_numpy()
    z = drivers["z_sum"].to_numpy()
    g_det = drivers["g_det"].to_numpy()

    held = make_gap_mask(idx, gaps=gaps, seed=seed, edge_pad=edge_pad, min_spacing=min_spacing)
    held_np = held.to_numpy()

    obs_true = ec_obs.reindex(idx)
    has_true = np.isfinite(obs_true.to_numpy(dtype=float))
    score_mask = held_np & has_true
    if not score_mask.any():
        return (float("nan"), {"n": 0}) if return_diag else float("nan")

    obs_masked = obs_true.copy()
    obs_masked[held_np] = np.nan
    y_obs = _ec_to_y(obs_masked.to_numpy(dtype=float), params)
    has_obs = np.isfinite(obs_masked.to_numpy(dtype=float))
    y_true_all = _ec_to_y(obs_true.to_numpy(dtype=float), params)

    flow_mode = cfg.bias_mode == "flow"
    gstate_mode = cfg.bias_mode == "gstate"
    eps_mode = cfg.bias_mode == "eps"
    logg_det = np.log(np.maximum(g_det, 1.0))

    dt_days = params.dt_sec / 86400.0
    var_logg = 0.0 if gstate_mode else (cfg.q_logg_per_day ** 2) * dt_days
    phi = float(np.exp(-params.dt_sec / (cfg.tau_b_days * 86400.0)))
    var_b = cfg.sigma_b ** 2 * (1.0 - phi ** 2)
    Q = np.diag([var_logg, var_b])
    R = cfg.r_std ** 2

    n = 2
    wm, wc, c = _ut_weights(n, cfg)

    def h_sigma(sig: np.ndarray, k: int) -> np.ndarray:
        if gstate_mode:
            g = np.exp(logg_det[k] + sig[:, 1])
            return _obs_log_ratio(g, z[k], params)
        g = np.exp(sig[:, 0])
        y = _obs_log_ratio(g, z[k], params)
        return y if (flow_mode or eps_mode) else y + sig[:, 1]

    m_filt = np.zeros((N, n))
    P_filt = np.zeros((N, n, n))
    m_pred = np.zeros((N, n))
    P_pred = np.zeros((N, n, n))
    D_cross = np.zeros((N, n, n))

    if gstate_mode:
        m = np.array([0.0, 0.0])
        P = np.diag([cfg.jitter, cfg.init_b_std ** 2])
    else:
        m = np.array([np.log(max(params.g0, 1.0)), 0.0])
        P = np.diag([cfg.init_logg_std ** 2, cfg.init_b_std ** 2])
    if has_obs[0]:
        m, P, _, _ = _update(m, P, y_obs[0], 0, h_sigma, wm, wc, c, R, cfg.jitter)
    m_filt[0], P_filt[0] = m, P
    m_pred[0], P_pred[0] = m, P

    # --- forward pass (identical dynamics to run_smoother, obs masked at gaps) ---
    for k in range(1, N):
        sig = _sigma_points(m_filt[k - 1], P_filt[k - 1], c, cfg.jitter)
        fsig = np.empty_like(sig)
        for j in range(sig.shape[0]):
            if gstate_mode:
                fsig[j, 0] = 0.0
                fsig[j, 1] = phi * sig[j, 1]
            else:
                g_prev = np.exp(sig[j, 0])
                bq = sig[j, 1] if flow_mode else 0.0
                g_new = _g_step(g_prev, q[k - 1] + bq, q[k] + bq, params.div2dt)
                if eps_mode:
                    g_new = g_new + sig[j, 1] * dt_days
                fsig[j, 0] = np.log(max(g_new, 1e-6))
                fsig[j, 1] = phi * sig[j, 1]
        mp = wm @ fsig
        dp = fsig - mp
        Pp = (wc[:, None, None] * dp[:, :, None] * dp[:, None, :]).sum(axis=0) + Q
        d0 = sig - m_filt[k - 1]
        Dk = (wc[:, None, None] * d0[:, :, None] * dp[:, None, :]).sum(axis=0)
        m_pred[k], P_pred[k], D_cross[k] = mp, Pp, Dk

        if has_obs[k]:
            m, P, _, _ = _update(mp, Pp, y_obs[k], k, h_sigma, wm, wc, c, R, cfg.jitter)
        else:
            m, P = mp, Pp
        m_filt[k], P_filt[k] = m, P

    # --- backward URTS smoother ---
    m_smooth = m_filt.copy()
    P_smooth = P_filt.copy()
    for k in range(N - 2, -1, -1):
        Pp = P_pred[k + 1] + cfg.jitter * np.eye(n)
        G = D_cross[k + 1] @ np.linalg.inv(Pp)
        m_smooth[k] = m_filt[k] + G @ (m_smooth[k + 1] - m_pred[k + 1])
        P_smooth[k] = P_filt[k] + G @ (P_smooth[k + 1] - P_pred[k + 1]) @ G.T

    # --- score the SMOOTHED predictive y-distribution at held-out points only ---
    # No update/correction here: these points were never assimilated, so this
    # is a genuine out-of-sample predictive score (the whole point of holding
    # them out), evaluated against the acausal (forward+backward) estimate
    # that gap-filling actually delivers.
    ll = 0.0
    n_obs = 0
    ec_true_list = []
    ec_hat_list = []
    ec_det_list = []
    for k in np.flatnonzero(score_mask):
        sig = _sigma_points(m_smooth[k], P_smooth[k], c, cfg.jitter)
        ysig = h_sigma(sig, k)
        y_mean = float(wm @ ysig)
        dy = ysig - y_mean
        S = float((wc * dy * dy).sum()) + R
        innov = y_true_all[k] - y_mean
        ll += -0.5 * (np.log(2.0 * np.pi * S) + innov * innov / S)
        n_obs += 1
        if return_diag:
            ec_true_list.append(obs_true.to_numpy(dtype=float)[k])
            ec_hat_list.append(_ec_from_y(y_mean, params))
            ec_det_list.append(drivers["ec_det"].to_numpy()[k])

    ll_out = float(ll) if n_obs > 0 else float("nan")
    if not return_diag:
        return ll_out

    if n_obs == 0:
        return ll_out, {"n": 0}
    ec_true = np.array(ec_true_list)
    ec_hat = np.array(ec_hat_list)
    ec_det = np.array(ec_det_list)
    diag = {
        "n": n_obs,
        "rmse": float(np.sqrt(np.mean((ec_hat - ec_true) ** 2))),
        "rmse_det": float(np.sqrt(np.mean((ec_det - ec_true) ** 2))),
    }
    return ll_out, diag


def _reconstruct_ec(m_arr, P_arr, z, p, wm, wc, c, jitter, flow_mode=False,
                    gstate_mode=False, logg_det=None):
    """Unscented transform of the state -> EC mean and 95% band.

    In flow/gstate modes the bias acts through g (already embedded), so the
    observation has no additive bias term; in obs mode it does.
    """
    N = m_arr.shape[0]
    ec_mean = np.empty(N)
    band = np.empty((N, 2))
    for k in range(N):
        sig = _sigma_points(m_arr[k], P_arr[k], c, jitter)
        if gstate_mode:
            g = np.exp(logg_det[k] + sig[:, 1])
            ysig = _obs_log_ratio(g, z[k], p)
        else:
            g = np.exp(sig[:, 0])
            ysig = _obs_log_ratio(g, z[k], p)
            if not flow_mode:
                ysig = ysig + sig[:, 1]
        y_mean = float(wm @ ysig)
        dy = ysig - y_mean
        y_var = float((wc * dy * dy).sum())
        y_sd = np.sqrt(max(y_var, 0.0))
        ec_mean[k] = _ec_from_y(y_mean, p)
        band[k, 0] = _ec_from_y(y_mean - 1.96 * y_sd, p)
        band[k, 1] = _ec_from_y(y_mean + 1.96 * y_sd, p)
    return ec_mean, band


# --------------------------------------------------------------------------- #
# Synthetic-gap tooling for validation
# --------------------------------------------------------------------------- #
def make_gap_mask(
    index: pd.DatetimeIndex,
    gaps: list[tuple[str, int]],
    seed: int = 0,
    edge_pad: str = "3D",
    min_spacing: str = "0D",
) -> pd.Series:
    """Build a boolean held-out mask by punching random gaps of given lengths.

    Parameters
    ----------
    index : pandas.DatetimeIndex
        The evaluation index.
    gaps : list of (length, count)
        Each entry punches ``count`` non-overlapping gaps of duration
        ``length`` (a pandas-parseable offset string, e.g. ``"12h"``, ``"3d"``).
    seed : int
        RNG seed for reproducibility.
    edge_pad : str
        Keep gaps at least this far from the series ends.
    min_spacing : str
        Minimum separation kept between ANY two punched gaps (not just gaps
        from the same ``gaps`` entry), regardless of order placed. Use this
        to make a batch of gaps behave as roughly independent held-out
        samples in a single pass (e.g. ``"10D"``), instead of relying on
        multiple random ``seed`` draws averaged together.

    Returns
    -------
    pandas.Series
        Boolean series aligned to ``index``; True where the sample is *held out*
        (to be treated as missing / imputed).
    """
    rng = np.random.default_rng(seed)
    held = pd.Series(False, index=index)
    pad = pd.Timedelta(edge_pad)
    spacing = pd.Timedelta(min_spacing)
    lo, hi = index[0] + pad, index[-1] - pad
    for length, count in gaps:
        dur = pd.Timedelta(length)
        for _ in range(count):
            for _try in range(100):
                t0 = lo + pd.Timedelta(
                    seconds=rng.uniform(0, max((hi - lo - dur).total_seconds(), 0))
                )
                sl = (index >= t0) & (index < t0 + dur)
                sl_spaced = (index >= t0 - spacing) & (index < t0 + dur + spacing)
                if sl.any() and not held[sl_spaced].any():
                    held[sl] = True
                    break
    return held


def gap_metrics(result: pd.DataFrame, truth: pd.Series, held: pd.Series) -> dict:
    """Compute imputation error over held-out samples (EC and log space)."""
    idx = result.index
    truth = truth.reindex(idx)
    held = held.reindex(idx).fillna(False).to_numpy()
    yhat = result["ec_smooth"].to_numpy()
    ytru = truth.to_numpy(dtype=float)
    det = result["ec_det"].to_numpy()
    m = held & np.isfinite(ytru)
    if not m.any():
        return {"n": 0}
    err = yhat[m] - ytru[m]
    err_det = det[m] - ytru[m]
    lerr = np.log(np.clip(yhat[m], 1e-6, None)) - np.log(np.clip(ytru[m], 1e-6, None))
    return {
        "n": int(m.sum()),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "rmse_det": float(np.sqrt(np.mean(err_det ** 2))),
        "bias": float(np.mean(err)),
        "rmse_log": float(np.sqrt(np.mean(lerr ** 2))),
    }
