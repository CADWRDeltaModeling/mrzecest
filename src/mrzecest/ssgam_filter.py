"""Unscented Kalman filter / RTS smoother for AFTERSYM (the ssgam model).

AFTERSYM's g-model and profile parameters are held at their fitted values; a
three-element state is estimated from observed Martinez EC:

    x = [log G, b_q, d]

``G``
    Antecedent outflow, stepped with the same log-space Crank-Nicolson g-model
    as :func:`mrzecest.ec_boundary.gcalc`, driven by ``q + b_q``. An optional
    G error (``g_error_per_day``, a random walk on ``log G``) lets it drift from
    the g-model; off by default, because it competes with the flow error for
    slow content.
``b_q``
    Flow error (cfs) in the area-adjusted NDO, an Ornstein-Uhlenbeck process with
    long memory ``tau_q_days`` and stationary std ``sigma_q_cfs``.
``d``
    Optional EC departure: a persistent model error added to ``log(EC - sb)``,
    OU with memory ``tau_dep_days`` and std ``sigma_dep``. Off by default
    (``sigma_dep = 0``); flow error alone carries the departure from AFTERSYM.

Observation (exactly :func:`mrzecest.ssgam.ssgam_kernel`), on the EC scale:

    EC = sb + exp(f(r) + d),   r = (x0 - xi_eff) / L(G (E/E_ref)**-kappa)

with observation error ``sigma_EC**2 = error_abs**2 + (error_rel (EC - sb))**2``
evaluated at the predicted EC. Near the fresh end-member EC barely responds to
G, so fresh water carries little information about outflow. Observations are
used as is, including values below ``sb``.

With a multi-station model and a dict of observations the state is
``[log G, b_q, d_1, ..., d_S]``: ``G`` and the flow error are shared and each
station has its own EC departure (``dep_common_fraction`` limits how much of a
shift common to all stations the departures may take). Each step assimilates the stations observed at
that step (diagonal observation error). A saline ceiling (``ocean_ec``) is
applied as in :func:`mrzecest.ssgam.profile_ec`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from vtools import cosine_lanczos

from mrzecest.ec_boundary import g_kernel
from mrzecest.ssgam import (
    MEMORY_GAMMA_DEFAULT, ec_est_ssgam, is_ssgam_yaml, kernel_args, profile_bounds, profile_ec,
    read_ssgam_yaml, station_models,
)

__all__ = ["SsgamFilterConfig", "compute_ssgam_drivers", "run_ssgam_filter", "transport_partition"]


@dataclass
class SsgamFilterConfig:
    """Prior and noise settings for :func:`run_ssgam_filter`.

    Parameters
    ----------
    tau_q_days, sigma_q_cfs : float
        OU memory (days) and stationary std (cfs) of the flow error ``b_q``.
    init_q_std : float or None
        Initial std of ``b_q``; ``None`` uses ``sigma_q_cfs``.
    tau_dep_days, sigma_dep : float
        OU memory (days) and stationary std (log units) of the EC departure
        ``d``. ``sigma_dep = 0`` turns it off.
    dep_common_fraction : float
        ``f`` in [0, 1]: the departures' prior (and process) covariance is
        ``sigma_dep**2 [(I - J) + f J]`` with ``J`` the average over stations.
        ``f = 1`` gives independent departures; ``f = 0`` lets them explain only
        differences between stations, so a shift common to all stations must go to
        the flow error. With one station ``f`` simply scales the departure variance.
    g_error_per_day : float
        Per-day std of a random walk on ``log G`` (the G error). Zero (default)
        attributes all transport error to the flow error.
    init_logg_std : float
        Initial std of ``log G``.
    error_abs : float
        Absolute EC observation error (uS/cm).
    error_rel : float
        Relative observation error on ``EC - sb``. It also stands for AFTERSYM's
        tidal-scale misfit; too small and the model-error states chase
        tidal-phase residuals that change sign within a gap.
    ut_alpha, ut_beta, ut_kappa : float
        Unscented-transform scaling (``ut_kappa = 0`` gives ``n + kappa = 3``).
    jitter : float
        Diagonal jitter added before factorization and inversion.
    """

    tau_q_days: float = 80.0
    sigma_q_cfs: float = 500.0
    init_q_std: float | None = None
    tau_dep_days: float = 5.0
    sigma_dep: float = 0.0
    dep_common_fraction: float = 1.0
    g_error_per_day: float = 0.0
    init_logg_std: float = 0.10
    error_abs: float = 150.0
    error_rel: float = 0.2
    ut_alpha: float = 1.0
    ut_beta: float = 2.0
    ut_kappa: float = 0.0
    jitter: float = 1e-9

    def __post_init__(self):
        for k in ("tau_q_days", "sigma_q_cfs", "tau_dep_days", "init_logg_std"):
            if not getattr(self, k) > 0.0:
                raise ValueError(f"{k} must be > 0, got {getattr(self, k)}")
        for k in ("g_error_per_day", "sigma_dep"):
            if getattr(self, k) < 0.0:
                raise ValueError(f"{k} must be >= 0, got {getattr(self, k)}")
        if not 0.0 <= self.dep_common_fraction <= 1.0:
            raise ValueError(f"dep_common_fraction must be in [0, 1], got {self.dep_common_fraction}")
        if self.error_abs < 0.0 or self.error_rel < 0.0 or self.error_abs + self.error_rel == 0.0:
            raise ValueError(f"Need error_abs, error_rel >= 0, not both 0; got {self.error_abs}, {self.error_rel}")


def compute_ssgam_drivers(ndo, elev, model_yaml, start=None, end=None):
    """Exogenous drivers and the deterministic AFTERSYM solution.

    Parameters
    ----------
    ndo, elev : pandas.Series or pandas.DataFrame
        Same contract as :func:`mrzecest.ssgam.ec_est_ssgam`.
    model_yaml : str
        AFTERSYM model YAML (``tide: model: ssgam``).
    start, end : timestamp-like, optional
        Evaluation window inside the NDO index.

    Returns
    -------
    drivers : pandas.DataFrame
        ``q`` (area-adjusted NDO, cfs), ``xi`` (energy-scaled displacement, km),
        ``energy`` (ft^2), ``g_det`` and ``ec_det`` (deterministic G and EC) of the
        reference station. A multi-station model adds ``xi_<s>`` and ``ec_det_<s>``
        for every station ``s``, the reference included.
    model : dict
        Validated model dict.
    """
    if not is_ssgam_yaml(model_yaml):
        raise ValueError(f"{model_yaml} is not an AFTERSYM (ssgam) model")
    model = read_ssgam_yaml(model_yaml)
    ec_det, comp = ec_est_ssgam(ndo, elev, model, start=start, end=end, return_components=True)
    drivers = pd.DataFrame({"q": comp["q"], "xi": comp["z_sum"], "energy": comp["energy"],
                            "g_det": comp["g"], "ec_det": ec_det})
    if model.get("stations"):
        for s, m in station_models(model).items():
            ec_s, comp_s = ec_est_ssgam(ndo, elev, m, start=start, end=end, return_components=True)
            drivers[f"xi_{s}"] = comp_s["z_sum"]
            drivers[f"ec_det_{s}"] = ec_s
    return drivers, model


class _LogProfile:
    """``f(r)`` of :func:`mrzecest.ssgam.eval_log_profile` with the spline built once."""

    def __init__(self, knots, coefs, degree):
        self.lo, self.hi = profile_bounds(knots, degree)
        self.spl = BSpline(np.asarray(knots, dtype=float), np.asarray(coefs, dtype=float), degree)
        d = self.spl.derivative()
        self.dlo, self.dhi = float(d(self.lo)), float(d(self.hi))

    def __call__(self, r):
        return (self.spl(np.clip(r, self.lo, self.hi)) + self.dlo * np.minimum(r - self.lo, 0.0)
                + self.dhi * np.maximum(r - self.hi, 0.0))


def _coordinate_scale(xi, energy, model):
    """``a_k`` with ``r_k = a_k G**(-b)`` (energy terms folded in)."""
    kw = kernel_args(model)
    b = kw["x2_exponent"]
    e = np.asarray(energy, dtype=float) / kw["energy_ref"]
    g_fac = np.power(e, -kw["energy_g_exponent"])
    L_fac = kw["x2_scale_km"] * np.power(g_fac / kw["g_ref"], b)
    return (kw["x_station_km"] - np.asarray(xi, dtype=float)) / L_fac


def _ut_weights(cfg, n):
    lam = cfg.ut_alpha**2 * (n + cfg.ut_kappa) - n
    c = n + lam
    wm = np.full(2 * n + 1, 0.5 / c)
    wc = wm.copy()
    wm[0] = lam / c
    wc[0] = lam / c + 1.0 - cfg.ut_alpha**2 + cfg.ut_beta
    return wm, wc, c


def _sigma_points(m, P, c, jitter):
    """Sigma points for stacked states: ``m`` (M, n), ``P`` (M, n, n) -> (M, 2n+1, n)."""
    n = m.shape[-1]
    L = np.linalg.cholesky(c * P + jitter * np.eye(n)).transpose(0, 2, 1)
    return np.concatenate([m[:, None, :], m[:, None, :] + L, m[:, None, :] - L], axis=1)


def _g_step_log(u_prev, q_prev, q_cur, a):
    """Vectorized log-space Crank-Nicolson g-model step (as ``ec_boundary.g_kernel``); returns log g."""
    c = u_prev + a * (q_prev - np.exp(u_prev) + q_cur)
    x = u_prev.copy()
    for _ in range(50):
        ex = np.exp(x)
        dx = (x - c + a * ex) / (1.0 + a * ex)
        x -= dx
        if np.max(np.abs(dx)) < 1e-12:
            break
    return x


def run_ssgam_filter(drivers, model, ec_obs, cfg=None, station_errors=None):
    """UKF forward pass and unscented RTS smoother for AFTERSYM.

    Parameters
    ----------
    drivers, model :
        As returned by :func:`compute_ssgam_drivers`.
    ec_obs : pandas.Series or dict of str to pandas.Series
        Observed EC (uS/cm), reindexed onto ``drivers.index``; NaN or absent
        samples are not assimilated. A Series is the reference station (Martinez).
        A dict keyed by station name (multi-station model; ``drivers`` must hold
        ``xi_<s>``) assimilates every listed station.
    cfg : SsgamFilterConfig, optional
    station_errors : dict of str to tuple of float, optional
        ``(error_abs, error_rel)`` per station, overriding ``cfg`` (dict ``ec_obs`` only).

    Returns
    -------
    pandas.DataFrame
        Indexed like ``drivers``:

        - ``ec_obs``: observations as assimilated (NaN where absent)
        - ``ec_det``: deterministic AFTERSYM
        - ``ec_filt``: forward (causal, real-time) estimate
        - ``ec_smooth``: smoothed estimate, with 95% band ``ec_lo``/``ec_hi``
        - ``g_det``, ``g_smooth``: antecedent outflow (cfs)
        - ``g_flow``: g-model re-integrated with ``q + dq`` from ``g_smooth[0]``;
          ``g_smooth / g_flow`` is the part of the transport correction due to
          the G error (see :func:`transport_partition`)
        - ``dq``, ``dq_sd``: smoothed flow error ``b_q`` and its posterior std (cfs)
        - ``dep_smooth``: smoothed EC departure (log units; zero when off)

        With dict ``ec_obs`` the per-station columns (``ec_*``, ``dep_smooth``) carry
        the suffix ``_<s>``.
        EC estimates are ``sb + exp(mean of log(EC - sb))`` (through the ceiling if
        any) and the band is +/-1.96 posterior std in that log space (state
        uncertainty only).
    """
    cfg = cfg or SsgamFilterConfig()
    if float(model.get("memory_gamma", MEMORY_GAMMA_DEFAULT)) != MEMORY_GAMMA_DEFAULT:
        raise ValueError("run_ssgam_filter supports only the g-model memory law (memory_gamma = 1)")
    idx = drivers.index
    N = len(idx)
    dt_sec = float((idx[1] - idx[0]).total_seconds())
    dt_days = dt_sec / 86400.0
    q = drivers["q"].to_numpy(dtype=float)
    energy = drivers["energy"].to_numpy(dtype=float)
    if isinstance(ec_obs, dict):
        views = station_models(model)
        names = list(ec_obs)
        unknown = [s for s in names if s not in views]
        if unknown:
            raise ValueError(f"stations {unknown} not in the model ({list(views)})")
        no_xi = [s for s in names if f"xi_{s}" not in drivers]
        if no_xi:
            raise ValueError(f"drivers lack xi_<s> for {no_xi}; compute them from the multi-station model")
        a_r = np.stack([_coordinate_scale(drivers[f"xi_{s}"], energy, views[s]) for s in names])
        obs = np.stack([ec_obs[s].squeeze().reindex(idx).to_numpy(dtype=float) for s in names])
        ec_det = [drivers[f"ec_det_{s}"].to_numpy(dtype=float) for s in names]
        errs = station_errors or {}
        suffix = [f"_{s}" for s in names]
    else:
        if station_errors:
            raise ValueError("station_errors requires dict ec_obs")
        names, errs, suffix = [None], {}, [""]
        a_r = _coordinate_scale(drivers["xi"], energy, model)[None]
        obs = ec_obs.squeeze().reindex(idx).to_numpy(dtype=float)[None]
        ec_det = [drivers["ec_det"].to_numpy(dtype=float)]
    err_abs = np.array([float(errs.get(s, (cfg.error_abs, cfg.error_rel))[0]) for s in names])
    err_rel = np.array([float(errs.get(s, (cfg.error_abs, cfg.error_rel))[1]) for s in names])
    n_st = len(names)
    negb = -float(model["x2_exponent"])
    sb = float(model["sb"])
    ocean_ec = model.get("ocean_ec")
    prof = _LogProfile(model["knots"], model["coefs"], int(model["spline_degree"]))
    beta = 10.0 ** float(model["beta_log10"])
    a_g = dt_sec / (2.0 * beta)
    has_obs = np.isfinite(obs)
    any_obs = has_obs.any(axis=0)

    phi_q = np.exp(-dt_days / cfg.tau_q_days)
    phi_d = np.exp(-dt_days / cfg.tau_dep_days)
    n = 2 + n_st
    J = np.full((n_st, n_st), 1.0 / n_st)
    dep_shape = cfg.sigma_dep**2 * ((np.eye(n_st) - J) + cfg.dep_common_fraction * J)
    Q = np.zeros((n, n))
    Q[0, 0] = cfg.g_error_per_day**2 * dt_days
    Q[1, 1] = cfg.sigma_q_cfs**2 * (1.0 - phi_q**2)
    Q[2:, 2:] = dep_shape * (1.0 - phi_d**2)
    wm, wc, c = _ut_weights(cfg, n)

    def update(m, P, k):
        j = np.flatnonzero(has_obs[:, k])
        sig = _sigma_points(m[None], P[None], c, cfg.jitter)[0]
        f = prof(a_r[j, k][None, :] * np.exp(negb * sig[:, 0])[:, None]) + sig[:, 2 + j]
        es = profile_ec(f, sb, ocean_ec)
        em = wm @ es
        de = es - em
        S = (de.T * wc) @ de + np.diag(err_abs[j] ** 2 + (err_rel[j] * (em - sb)) ** 2)
        C = ((sig - m).T * wc) @ de
        K = np.linalg.solve(S, C.T).T
        P_new = P - K @ S @ K.T
        return m + K @ (obs[j, k] - em), 0.5 * (P_new + P_new.T)

    m_filt = np.zeros((N, n))
    P_filt = np.zeros((N, n, n))
    m_pred = np.zeros((N, n))
    P_pred = np.zeros((N, n, n))
    D_cross = np.zeros((N, n, n))

    init_q = cfg.sigma_q_cfs if cfg.init_q_std is None else cfg.init_q_std
    m = np.concatenate([[np.log(float(model["g0"])), 0.0], np.zeros(n_st)])
    P = np.zeros((n, n))
    P[0, 0], P[1, 1] = cfg.init_logg_std**2, init_q**2
    P[2:, 2:] = dep_shape
    m_pred[0], P_pred[0] = m, P
    if any_obs[0]:
        m, P = update(m, P, 0)
    m_filt[0], P_filt[0] = m, P

    for k in range(1, N):
        sig = _sigma_points(m_filt[k - 1][None], P_filt[k - 1][None], c, cfg.jitter)[0]
        fsig = np.empty_like(sig)
        fsig[:, 0] = _g_step_log(sig[:, 0], q[k - 1] + sig[:, 1], q[k] + sig[:, 1], a_g)
        fsig[:, 1] = phi_q * sig[:, 1]
        fsig[:, 2:] = phi_d * sig[:, 2:]
        mp = wm @ fsig
        dp = fsig - mp
        m_pred[k] = mp
        P_pred[k] = (dp.T * wc) @ dp + Q
        D_cross[k] = ((sig - m_filt[k - 1]).T * wc) @ dp
        if any_obs[k]:
            m_filt[k], P_filt[k] = update(mp, P_pred[k], k)
        else:
            m_filt[k], P_filt[k] = mp, P_pred[k]

    gain = D_cross[1:] @ np.linalg.inv(P_pred[1:] + cfg.jitter * np.eye(n))
    m_smooth = m_filt.copy()
    P_smooth = P_filt.copy()
    for k in range(N - 2, -1, -1):
        Gk = gain[k]
        m_smooth[k] = m_filt[k] + Gk @ (m_smooth[k + 1] - m_pred[k + 1])
        P_smooth[k] = P_filt[k] + Gk @ (P_smooth[k + 1] - P_pred[k + 1]) @ Gk.T

    def reconstruct(m_arr, P_arr, s, chunk=100_000):
        ym = np.empty(N)
        ysd = np.empty(N)
        for i0 in range(0, N, chunk):
            sl = slice(i0, i0 + chunk)
            P_sym = 0.5 * (P_arr[sl] + P_arr[sl].transpose(0, 2, 1))
            sig = _sigma_points(m_arr[sl], P_sym, c, cfg.jitter)
            ys = prof(a_r[s, sl, None] * np.exp(negb * sig[..., 0])) + sig[..., 2 + s]
            ym[sl] = ys @ wm
            ysd[sl] = np.sqrt(np.maximum(((ys - ym[sl, None]) ** 2) @ wc, 0.0))
        return ym, ysd

    g_smooth = np.exp(m_smooth[:, 0])
    g_flow = g_kernel(q + m_smooth[:, 1], beta, g_smooth[0], dt_sec)
    cols = {}
    for s, sfx in enumerate(suffix):
        yf, _ = reconstruct(m_filt, P_filt, s)
        ys, ysd = reconstruct(m_smooth, P_smooth, s)
        cols.update({
            f"ec_obs{sfx}": obs[s],
            f"ec_det{sfx}": ec_det[s],
            f"ec_filt{sfx}": profile_ec(yf, sb, ocean_ec),
            f"ec_smooth{sfx}": profile_ec(ys, sb, ocean_ec),
            f"ec_lo{sfx}": profile_ec(ys - 1.96 * ysd, sb, ocean_ec),
            f"ec_hi{sfx}": profile_ec(ys + 1.96 * ysd, sb, ocean_ec),
            f"dep_smooth{sfx}": m_smooth[:, 2 + s],
        })
    out = pd.DataFrame(
        {
            **cols,
            "g_det": drivers["g_det"].to_numpy(dtype=float),
            "g_smooth": g_smooth,
            "g_flow": g_flow,
            "dq": m_smooth[:, 1],
            "dq_sd": np.sqrt(np.maximum(P_smooth[:, 1, 1], 0.0)),
        },
        index=idx,
    )
    out.attrs["sigma_q_cfs"] = cfg.sigma_q_cfs
    return out


def transport_partition(res, period="30D"):
    """Split the smoothed transport correction between flow error and G error.

    ``log(g_smooth / g_det) = log(g_flow / g_det) + log(g_smooth / g_flow)``: the
    first term is what the flow error ``dq`` produces through the g-model, the
    second what the G error adds.

    Parameters
    ----------
    res : pandas.DataFrame
        Output of :func:`run_ssgam_filter` (or a regular slice of it).
    period : str
        Cutoff separating long from short periods (cosine-Lanczos low-pass).

    Returns
    -------
    pandas.DataFrame
        Rows ``flow`` and ``g``; columns ``std`` (log G units) and ``std_short``,
        the std at periods shorter than ``period``.
    """
    parts = {"flow": np.log(res["g_flow"] / res["g_det"]), "g": np.log(res["g_smooth"] / res["g_flow"])}
    rows = {}
    for name, s in parts.items():
        short = s - cosine_lanczos(s, period)
        rows[name] = {"std": float(s.std()), "std_short": float(np.nanstd(short.to_numpy()))}
    return pd.DataFrame(rows).T
