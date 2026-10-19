"""Regularized net Delta outflow correction inferred from Martinez EC.

Treats the UKF flow-bias state as a physical correction ``dq`` (cfs) to the
NDO driving the g-model, rather than as a nuisance absorber. The state is

    x = [log g, dq, d(dq)/dt]

where ``dq`` follows a Matern-3/2 (critically damped second-order) prior with
length scale ``length_days`` and stationary std ``sigma_cfs``. Compared with
the first-order OU prior of ``ec_filter.run_smoother(bias_mode="flow")``,
whose spectrum falls as f**-2, the Matern-3/2 spectrum

    S(w) ~ (lam**2 + w**2)**-2,   lam = sqrt(3) / length_days

falls as f**-4, so spring-neap and synoptic content is suppressed much more
strongly for the same long-period variance. Fortnightly filling/draining is
already carried by the area-weighted subtidal d(eta)/dt term inside ``q``.

Kernel and g-model parameters are held fixed at the fitted model YAML values.
By default the g-model carries no process noise (``q_logg_per_day=0``), so all
transport discrepancy must be explained as an outflow correction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mrzecest.ec_filter import (
    ModelParams,
    _ec_to_y,
    _g_step,
    _obs_log_ratio,
    _reconstruct_ec,
    _sigma_points,
    _update,
    _ut_weights,
)

__all__ = [
    "CorrectionConfig",
    "matern32_discrete",
    "run_ndo_correction",
    "daily_correction",
]


@dataclass
class CorrectionConfig:
    """Settings for the regularized NDO-correction smoother.

    Parameters
    ----------
    length_days : float
        Matern-3/2 length scale of ``dq``. The integral correlation time is
        ``2 * length_days / sqrt(3)`` (about 1.15 * length_days), comparable
        to the OU ``tau_b_days`` of the earlier flow mode.
    sigma_cfs : float
        Stationary prior std of ``dq`` (cfs).
    q_logg_per_day : float
        Per-day std of a log(g) random walk (g-model structural error). Zero
        attributes all transport error to outflow.
    r_std : float
        Observation noise std in log-EC-ratio space.
    init_logg_std : float
        Initial transport-state std (log g).
    alpha, beta_ut, kappa : float
        Unscented transform parameters (n = 3; kappa = 0 gives n + kappa = 3).
    jitter : float
        Diagonal jitter for factorization/inversion.
    """

    length_days: float = 60.0
    sigma_cfs: float = 800.0
    q_logg_per_day: float = 0.0
    r_std: float = 0.05
    init_logg_std: float = 0.10
    alpha: float = 1.0
    beta_ut: float = 2.0
    kappa: float = 0.0
    jitter: float = 1e-9

    def __post_init__(self):
        if self.length_days <= 0.0:
            raise ValueError(f"length_days must be > 0, got {self.length_days}")
        if self.sigma_cfs <= 0.0:
            raise ValueError(f"sigma_cfs must be > 0, got {self.sigma_cfs}")


def matern32_discrete(
    length_days: float, sigma: float, dt_days: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact discretization of the Matern-3/2 SDE for ``[dq, d(dq)/dt]``.

    Parameters
    ----------
    length_days : float
        Length scale (days).
    sigma : float
        Stationary std of ``dq``.
    dt_days : float
        Step (days).

    Returns
    -------
    A : ndarray (2, 2)
        Transition matrix ``expm(F dt)``.
    Q : ndarray (2, 2)
        Discrete process-noise covariance ``Pinf - A Pinf A^T``.
    Pinf : ndarray (2, 2)
        Stationary covariance ``diag(sigma**2, (lam*sigma)**2)``.
    """
    lam = np.sqrt(3.0) / length_days
    e = np.exp(-lam * dt_days)
    A = e * np.array(
        [[1.0 + lam * dt_days, dt_days], [-(lam**2) * dt_days, 1.0 - lam * dt_days]]
    )
    Pinf = np.diag([sigma**2, (lam * sigma) ** 2])
    Q = Pinf - A @ Pinf @ A.T
    Q = 0.5 * (Q + Q.T)
    return A, Q, Pinf


def run_ndo_correction(
    drivers: pd.DataFrame,
    params: ModelParams,
    ec_obs: pd.Series,
    cfg: CorrectionConfig | None = None,
) -> pd.DataFrame:
    """UKF + URTS smoother for a regularized outflow correction.

    Parameters
    ----------
    drivers, params :
        As returned by :func:`mrzecest.ec_filter.compute_drivers`.
    ec_obs : pandas.Series
        Observed Martinez EC (uS/cm); NaN or absent samples are not assimilated.
    cfg : CorrectionConfig, optional
        Prior and noise settings.

    Returns
    -------
    pandas.DataFrame
        Indexed like ``drivers`` with columns ``ec_obs``, ``ec_det``,
        ``ec_smooth``, ``ec_lo``, ``ec_hi`` (95% band), ``g_det``,
        ``g_smooth``, ``dq`` (smoothed outflow correction, cfs), ``dq_sd``
        (its posterior std) and ``dq_rate`` (cfs/day). Corrected modified NDO
        is ``drivers["q"] + dq``.
    """
    cfg = cfg or CorrectionConfig()
    idx = drivers.index
    N = len(idx)
    q = drivers["q"].to_numpy(dtype=float)
    z = drivers["z_sum"].to_numpy(dtype=float)

    obs = ec_obs.reindex(idx).to_numpy(dtype=float)
    has_obs = np.isfinite(obs)
    y_obs = _ec_to_y(obs, params)

    dt_days = params.dt_sec / 86400.0
    A, Qb, Pinf = matern32_discrete(cfg.length_days, cfg.sigma_cfs, dt_days)
    n = 3
    Q = np.zeros((n, n))
    Q[0, 0] = cfg.q_logg_per_day**2 * dt_days
    Q[1:, 1:] = Qb
    R = cfg.r_std**2
    wm, wc, c = _ut_weights(n, cfg)

    def h_sigma(sig: np.ndarray, k: int) -> np.ndarray:
        return _obs_log_ratio(np.exp(sig[:, 0]), z[k], params)

    m_filt = np.zeros((N, n))
    P_filt = np.zeros((N, n, n))
    m_pred = np.zeros((N, n))
    P_pred = np.zeros((N, n, n))
    D_cross = np.zeros((N, n, n))

    m = np.array([np.log(max(params.g0, 1.0)), 0.0, 0.0])
    P = np.zeros((n, n))
    P[0, 0] = cfg.init_logg_std**2
    P[1:, 1:] = Pinf
    if has_obs[0]:
        m, P, _, _ = _update(m, P, y_obs[0], 0, h_sigma, wm, wc, c, R, cfg.jitter)
    m_filt[0], P_filt[0] = m, P
    m_pred[0], P_pred[0] = m, P

    for k in range(1, N):
        sig = _sigma_points(m_filt[k - 1], P_filt[k - 1], c, cfg.jitter)
        fsig = np.empty_like(sig)
        fsig[:, 1:] = sig[:, 1:] @ A.T
        for j in range(sig.shape[0]):
            g_new = _g_step(
                np.exp(sig[j, 0]), q[k - 1] + sig[j, 1], q[k] + fsig[j, 1], params.div2dt
            )
            fsig[j, 0] = np.log(max(g_new, 1e-6))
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

    m_smooth = m_filt.copy()
    P_smooth = P_filt.copy()
    eye = cfg.jitter * np.eye(n)
    for k in range(N - 2, -1, -1):
        G = D_cross[k + 1] @ np.linalg.inv(P_pred[k + 1] + eye)
        m_smooth[k] = m_filt[k] + G @ (m_smooth[k + 1] - m_pred[k + 1])
        P_smooth[k] = P_filt[k] + G @ (P_smooth[k + 1] - P_pred[k + 1]) @ G.T

    ec_smooth, ec_band = _reconstruct_ec(
        m_smooth, P_smooth, z, params, wm, wc, c, cfg.jitter, flow_mode=True
    )

    out = pd.DataFrame(
        {
            "ec_obs": obs,
            "ec_det": drivers["ec_det"].to_numpy(dtype=float),
            "ec_smooth": ec_smooth,
            "ec_lo": ec_band[:, 0],
            "ec_hi": ec_band[:, 1],
            "g_det": drivers["g_det"].to_numpy(dtype=float),
            "g_smooth": np.exp(m_smooth[:, 0]),
            "dq": m_smooth[:, 1],
            "dq_sd": np.sqrt(np.maximum(P_smooth[:, 1, 1], 0.0)),
            "dq_rate": m_smooth[:, 2],
        },
        index=idx,
    )
    out.attrs["length_days"] = cfg.length_days
    out.attrs["sigma_cfs"] = cfg.sigma_cfs
    return out


def daily_correction(
    result: pd.DataFrame, ndo_daily: pd.Series, sigma_cfs: float
) -> pd.DataFrame:
    """Aggregate the smoothed correction to daily values and apply it to NDO.

    Parameters
    ----------
    result : pandas.DataFrame
        Output of :func:`run_ndo_correction` (regular sub-daily index).
    ndo_daily : pandas.Series
        Daily NDO (cfs) to be corrected, e.g. NDOI.
    sigma_cfs : float
        Prior std of ``dq`` used in the run, for the information fraction.

    Returns
    -------
    pandas.DataFrame
        Daily (complete days only) with ``ndo``, ``dq``, ``dq_sd``,
        ``ndo_corrected``, ``ndo_corrected_lo``/``_hi`` (95%) and ``info`` =
        1 - posterior/prior variance (0: prior only, 1: fully determined by EC).
    """
    per_day = int(pd.Timedelta("1D") / (result.index[1] - result.index[0]))
    full = result["dq"].resample("D").count() == per_day
    dq = result["dq"].resample("D").mean()[full]
    # Smooth prior: within-day correlation ~1, so daily-mean variance ~ mean variance.
    var = (result["dq_sd"] ** 2).resample("D").mean()[full]
    sd = np.sqrt(var)
    ndo = ndo_daily.reindex(dq.index)
    out = pd.DataFrame(
        {
            "ndo": ndo,
            "dq": dq,
            "dq_sd": sd,
            "ndo_corrected": ndo + dq,
            "ndo_corrected_lo": ndo + dq - 1.96 * sd,
            "ndo_corrected_hi": ndo + dq + 1.96 * sd,
            "info": 1.0 - var / sigma_cfs**2,
        }
    )
    out.index.name = "date"
    return out
