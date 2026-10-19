"""Seasonal NDO correction inferred from Martinez EC with a fixed EC model.

The correction added to the outflow driving the g-model is

    dq(t) = A_y(t) * S(doy(t))

``S`` is a cubic B-spline in day of year that is zero, with zero slope, at and
outside the first and last seasonal knots; ``A_y`` is a multiplier for each
calendar year. Stage 1 fits ``S`` with every ``A_y = 1`` (a common seasonal
correction); stage 2 fits the ``A_y`` with ``S`` held fixed. The EC model,
AFTERSYM (``tide_model: ssgam``), AFTER with the tidal gate
(``tide_model: gate``) or the displacement model (``tide_model: dsg``), stays at its fitted values.

With ``periodic=True`` ``S`` is instead a periodic cubic B-spline over the
year (no forced zeros; leap years are scaled onto 365 days), and the year
multiplier is interpolated linearly between mid-year (Jul 1) anchors so the
correction does not jump at New Year. The years must then be consecutive.

The objective is daily-mean EC in uS/cm with equal weights, restricted to a
seasonal fit window (or every covered day), so fresh, high-flow periods carry
little weight.

:class:`TimeSplineProblem` / :func:`fit_time_spline` drop the shared seasonal
shape: the correction is a general cubic B-spline in time with monthly knots,
fitted independently on each optimization period, with the adjustment period
staggered one month beyond it at each end.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import scipy.optimize
import scipy.sparse
from scipy.interpolate import BSpline

from mrzecest.ec_boundary import (
    _sigmoid, build_common_features, ec_kernel, ec_kernel_dsg, g_kernel, ndo_mod,
)
from mrzecest.fitting_util import validate_model
from mrzecest.ssgam import MEMORY_GAMMA_DEFAULT, PAD, kernel_args, ssgam_kernel, validate_ssgam_model

logger = logging.getLogger(__name__)

__all__ = ["doy_of", "seasonal_knots", "seasonal_basis", "periodic_seasonal_basis", "SeasonalProblem",
           "fit_seasonal_correction", "TimeSplineProblem", "fit_time_spline"]

_REF_YEAR = 2001  # non-leap reference year for "MM-DD" day-of-year conversion
DEGREE = 3
PERIOD = 365.0


def doy_of(mmdd):
    """Zero-based day of year of a ``"MM-DD"`` string in a non-leap year."""
    return float(pd.Timestamp(f"{_REF_YEAR}-{mmdd}").dayofyear - 1)


def seasonal_knots(dates):
    """Clamped cubic knot vector from ascending ``"MM-DD"`` dates.

    The first and last dates bound the support; the dates between are interior
    knots. At least one interior knot is required.
    """
    d = np.array([doy_of(s) for s in dates])
    if d.size < 3:
        raise ValueError("Need at least three seasonal knot dates (two bounds and one interior).")
    if (np.diff(d) <= 0).any():
        raise ValueError(f"Seasonal knot dates must be strictly increasing within a year: {dates}")
    return np.concatenate([np.full(DEGREE + 1, d[0]), d[1:-1], np.full(DEGREE + 1, d[-1])])


def seasonal_basis(doy, knots):
    """Free B-spline columns of ``S`` at fractional day of year ``doy``.

    The first two and last two coefficients are fixed at zero, so ``S`` and its
    slope vanish at both bounds; rows outside the support are zero.

    Returns
    -------
    numpy.ndarray, shape (len(doy), n_basis - 4)
    """
    doy = np.asarray(doy, dtype=float)
    lo, hi = knots[DEGREE], knots[-DEGREE - 1]
    inside = (doy >= lo) & (doy <= hi)
    B = np.zeros((doy.size, knots.size - DEGREE - 1))
    if inside.any():
        B[inside] = BSpline.design_matrix(doy[inside], knots, DEGREE).toarray()
    return B[:, 2:-2]


def periodic_seasonal_basis(doy, knot_doys, period=PERIOD):
    """Periodic cubic B-spline columns in day of year.

    Parameters
    ----------
    doy : array-like
        Fractional day of year, any real value (wrapped by ``period``).
    knot_doys : array-like
        Strictly increasing knot positions within one period; one column each.
    period : float

    Returns
    -------
    numpy.ndarray, shape (len(doy), len(knot_doys))
    """
    k = np.asarray(knot_doys, dtype=float)
    n = k.size
    if n < DEGREE + 1:
        raise ValueError(f"Need at least {DEGREE + 1} periodic knots, got {n}.")
    if (np.diff(k) <= 0).any() or k[-1] - k[0] >= period:
        raise ValueError(f"Periodic knots must increase strictly within one period: {knot_doys}")
    t = np.concatenate([k[-DEGREE:] - period, k, k[:DEGREE + 1] + period])
    x = np.mod(np.asarray(doy, dtype=float) - k[0], period) + k[0]
    B = BSpline.design_matrix(x, t, DEGREE).toarray()
    B[:, :DEGREE] += B[:, n:]
    return B[:, :n]


def _scaled_doy(idx):
    """Fractional day of year scaled onto 365 days (leap years compressed)."""
    days_in_year = np.where(idx.is_leap_year, 366.0, 365.0)
    return _fractional_doy(idx) * PERIOD / days_in_year


def _fractional_doy(idx):
    return (idx.dayofyear - 1).to_numpy(dtype=float) + (idx.hour * 60 + idx.minute).to_numpy() / 1440.0


class _ForwardModel:
    """Fixed EC model with an outflow correction, plus daily-mean observed EC.

    Subclasses set ``self.target`` (boolean per day) and provide ``dq``.
    """

    def __init__(self, model, ndo, elev, ec_obs, *, start, end, min_coverage):
        tide = model.get("tide_model")
        if tide == "ssgam":
            validate_ssgam_model(model)
            if float(model.get("memory_gamma", MEMORY_GAMMA_DEFAULT)) != MEMORY_GAMMA_DEFAULT:
                raise ValueError("seasonal inverse supports only the g-model memory law (memory_gamma = 1)")
        elif tide in ("gate", "dsg"):
            validate_model(model)
        else:
            raise ValueError(f"tide_model must be 'ssgam', 'gate' or 'dsg', got {tide!r}")
        self.model = model
        ctx = build_common_features(ndo=ndo, elev=elev, filter_setup=model["filter_setup"], pad=PAD,
                                    start=start, end=end)
        self.index = ctx["eval_index"]
        self.q0 = ndo_mod(ctx["ndo"], ctx["d_elev_filt"], model["area_coef"], None, 0.0).squeeze().to_numpy(
            dtype=float)
        self.z_sum = ctx["Z"].to_numpy(dtype=float) @ np.asarray(model["afilt"], dtype=float)
        self.dt_sec = float(ctx["dt"].total_seconds())
        self.beta = 10.0 ** float(model["beta_log10"])
        self.energy = ctx["energy"].squeeze().to_numpy(dtype=float)
        if tide == "ssgam":
            self.kargs = kernel_args(model)
        else:
            self.lew = 1.0 / (1.0 + ctx["energy"].squeeze().to_numpy(dtype=float) / model["front"]["energy_ref"])

        days, self.day_code = np.unique(self.index.normalize(), return_inverse=True)
        self.days = pd.DatetimeIndex(days)
        self.n_per_day = np.bincount(self.day_code).astype(float)
        obs = ec_obs.squeeze().reindex(self.index).to_numpy(dtype=float)
        ok = np.isfinite(obs)
        n_ok = np.bincount(self.day_code, weights=ok.astype(float), minlength=self.days.size)
        sums = np.bincount(self.day_code, weights=np.where(ok, obs, 0.0), minlength=self.days.size)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.obs_daily = sums / n_ok
        self.covered = (n_ok >= min_coverage * self.n_per_day) & (self.n_per_day > 0)

    def ec(self, dq):
        """Model EC (uS/cm) at each step with ``dq`` added to the driving outflow."""
        m = self.model
        if m["tide_model"] == "ssgam":
            g = g_kernel(self.q0 + dq, self.beta, float(m["g0"]), self.dt_sec)
            return ssgam_kernel(g, self.z_sum, energy=self.energy, **self.kargs)[0]
        # mirrors ec_est: two g passes with the stratification term, both from g0 = 5000
        base = self.q0 + dq
        fr = m["front"]
        g_base = g_kernel(base, self.beta, 5000.0, self.dt_sec)
        w_front = _sigmoid((g_base - fr["gthr"]) / max(1e-6, fr["width_frac"] * fr["gthr"]))
        g = g_kernel(base - m["energy_coef"] * w_front * self.lew, self.beta, 5000.0, self.dt_sec)
        if m["tide_model"] == "dsg":
            return ec_kernel_dsg(g, self.z_sum, m["b0"], m["b1"], m["npow"], m["so"], m["sb"],
                                 float(m["x_station_km"]), float(m["profile_exponent"]),
                                 float(m.get("so_x2_scale_km", 0.0)), float(m.get("so_x2_exponent", 0.0)))
        width_tide = max(1e-6, float(m.get("width_frac_tide", 0.6)) * m["g_thr_tide"])
        return ec_kernel(g, self.z_sum, m["b0"], m["b1"], m["npow"], m["so"], m["sb"],
                         m["g_thr_tide"], width_tide)

    def daily_mean(self, x):
        return np.bincount(self.day_code, weights=x, minlength=self.days.size) / self.n_per_day

    def residual_daily(self, dq):
        """Model minus observed daily-mean EC on the target days."""
        return self.daily_mean(self.ec(dq))[self.target] - self.obs_daily[self.target]


class SeasonalProblem(_ForwardModel):
    """Seasonal-shape correction ``dq = A_y * S(doy)`` and its daily-mean EC targets.

    Parameters
    ----------
    model : dict
        Validated model dict, ``tide_model`` ``"ssgam"`` (AFTERSYM) or
        ``"gate"`` (AFTER); held fixed.
    ndo, elev, ec_obs : pandas.Series or pandas.DataFrame
        Regular NDO (cfs), stage (ft, padded by 9 days) and observed EC (uS/cm).
    start, end : timestamp-like
        Simulation window (include spin-up before the first target season).
    years : sequence of int
        Calendar years that receive a correction.
    knot_dates : sequence of str
        ``"MM-DD"`` seasonal knot dates: support bounds and interior knots, or,
        with ``periodic``, the periodic knots (at least four).
    fit_window : tuple of str or None
        ``("MM-DD", "MM-DD")`` day-of-year range of daily-mean EC targets;
        None targets every covered day of the years.
    min_coverage : float
        Minimum fraction of valid observations for a target day.
    periodic : bool
        Periodic shape with the year multiplier interpolated between Jul 1
        anchors (see module docstring). Requires consecutive years.
    groups : sequence of str or None
        Periodic mode only: a group label per year; each group has its own
        shape ``S_g``, and ``dq(t) = sum_y w_y(t) A_y S_{g(y)}(doy)`` with the
        Jul 1 anchor weights ``w_y``. None (or one label) is a single shape.
        ``theta`` stacks the groups' coefficients in ``group_names`` order.
    """

    def __init__(self, model, ndo, elev, ec_obs, *, start, end, years, knot_dates,
                 fit_window=("07-01", "10-31"), min_coverage=0.9, periodic=False, groups=None):
        super().__init__(model, ndo, elev, ec_obs, start=start, end=end, min_coverage=min_coverage)
        self.years = [int(y) for y in years]
        self.periodic = bool(periodic)
        if groups is None:
            groups = ["all"] * len(self.years)
        if len(groups) != len(self.years):
            raise ValueError(f"need one group per year: {len(groups)} groups, {len(self.years)} years")
        self.group_names = list(dict.fromkeys(groups))
        self.year_group = np.array([self.group_names.index(g) for g in groups])
        if len(self.group_names) > 1 and not self.periodic:
            raise ValueError("groups require periodic mode")
        year = self.index.year.to_numpy()
        self.year_idx = np.full(year.size, -1)
        for i, y in enumerate(self.years):
            self.year_idx[year == y] = i
        if self.periodic:
            if self.years != list(range(self.years[0], self.years[0] + len(self.years))):
                raise ValueError(f"periodic mode needs consecutive years, got {self.years}")
            self.knots = np.array([doy_of(d) for d in knot_dates])
            self.B = periodic_seasonal_basis(_scaled_doy(self.index), self.knots)
            t0 = self.index[0]
            t_days = ((self.index - t0) / pd.Timedelta("1D")).to_numpy(dtype=float)
            anchor_days = np.array([(pd.Timestamp(y, 7, 1) - t0) / pd.Timedelta("1D") for y in self.years])
            # neighbouring anchors and weight of the later one; constant beyond the end anchors
            pos = np.clip(np.searchsorted(anchor_days, t_days, side="right") - 1, 0, len(self.years) - 1)
            nxt = np.minimum(pos + 1, len(self.years) - 1)
            span = anchor_days[nxt] - anchor_days[pos]
            with np.errstate(invalid="ignore", divide="ignore"):
                frac = np.where(span > 0, (t_days - anchor_days[pos]) / span, 0.0)
            self.anchor_lo, self.anchor_hi, self.anchor_frac = pos, nxt, np.clip(frac, 0.0, 1.0)
        else:
            self.knots = seasonal_knots(knot_dates)
            self.B = seasonal_basis(_fractional_doy(self.index), self.knots)
            self.B[self.year_idx < 0] = 0.0
        self.n_basis = self.B.shape[1]
        self.n_shape = self.n_basis * len(self.group_names)

        in_years = np.isin(self.days.year, self.years)
        if fit_window is None:
            self.target = in_years & self.covered
        else:
            lo, hi = doy_of(fit_window[0]), doy_of(fit_window[1])
            ddoy = (self.days.dayofyear - 1).to_numpy(dtype=float)
            self.target = in_years & (ddoy >= lo) & (ddoy <= hi) & self.covered
        if not self.target.any():
            raise ValueError("No target days: check years, fit_window and observation coverage.")
        logger.info("seasonal problem: %d steps, %d target days, %d free shape coefs, %d years, periodic=%s, "
                    "groups=%s", self.index.size, int(self.target.sum()), self.n_shape, len(self.years),
                    self.periodic, self.group_names)

    def shape_basis(self, doy):
        """Columns of one group's ``S`` at day of year ``doy`` (for plotting ``S``)."""
        if self.periodic:
            return periodic_seasonal_basis(doy, self.knots)
        return seasonal_basis(doy, self.knots)

    def group_theta(self, theta, group):
        """Shape coefficients of ``group`` (name) from the stacked ``theta``."""
        g = self.group_names.index(group)
        return np.asarray(theta, dtype=float)[g * self.n_basis:(g + 1) * self.n_basis]

    def dq(self, theta, amps):
        """Correction (cfs) at each step for shape coefs ``theta`` and year multipliers ``amps``."""
        amps = np.asarray(amps, dtype=float)
        theta = np.asarray(theta, dtype=float)
        if self.periodic:
            S = self.B @ theta.reshape(len(self.group_names), self.n_basis).T
            rows = np.arange(S.shape[0])
            lo, hi, f = self.anchor_lo, self.anchor_hi, self.anchor_frac
            return ((1.0 - f) * amps[lo] * S[rows, self.year_group[lo]]
                    + f * amps[hi] * S[rows, self.year_group[hi]])
        a = np.where(self.year_idx >= 0, amps[np.maximum(self.year_idx, 0)], 0.0)
        return a * (self.B @ theta)


class TimeSplineProblem(_ForwardModel):
    """General correction ``dq(t) = B(t) @ theta``: cubic B-splines in time with monthly knots.

    Each segment is an optimization period ``(opt_start, opt_end)``; its
    adjustment period runs from ``stagger_months`` before ``opt_start`` to
    ``stagger_months`` after ``opt_end``. With ``stagger_months > 0`` the
    spline and its slope are zero at both adjustment ends; with 0 the end
    coefficients are free. Segments have independent coefficients.

    Parameters
    ----------
    model, ndo, elev, ec_obs, start, end, min_coverage :
        As for :class:`SeasonalProblem`.
    segments : sequence of (timestamp-like, timestamp-like)
        Inclusive optimization periods; ``opt_start`` and the day after
        ``opt_end`` must be first days of months.
    stagger_months : int
        Months between each optimization end and its adjustment end.
    """

    def __init__(self, model, ndo, elev, ec_obs, *, start, end, segments, stagger_months=1,
                 min_coverage=0.9):
        super().__init__(model, ndo, elev, ec_obs, start=start, end=end, min_coverage=min_coverage)
        if stagger_months < 0:
            raise ValueError(f"stagger_months must be >= 0, got {stagger_months}")
        t0 = self.index[0]
        t = ((self.index - t0) / pd.Timedelta("1D")).to_numpy(dtype=float)
        rows, cols, vals = [], [], []
        self.knot_dates, self.segment_cols = [], []
        self.target = np.zeros(self.days.size, dtype=bool)
        ncol = 0
        for opt_start, opt_end in segments:
            os_, oe_next = pd.Timestamp(opt_start), pd.Timestamp(opt_end) + pd.Timedelta("1D")
            if os_.day != 1 or oe_next.day != 1:
                raise ValueError(f"Segment ({opt_start}, {opt_end}) must start and end on month boundaries.")
            adj = pd.date_range(os_ - pd.DateOffset(months=stagger_months),
                                oe_next + pd.DateOffset(months=stagger_months), freq="MS")
            if adj[0] < t0 or adj[-1] > self.index[-1] + pd.Timedelta("1D"):
                raise ValueError(f"Adjustment period {adj[0]:%Y-%m-%d}..{adj[-1]:%Y-%m-%d} exceeds the simulation.")
            kd = ((adj - t0) / pd.Timedelta("1D")).to_numpy(dtype=float)
            if kd.size < 3:
                raise ValueError("Each adjustment period must span at least two months.")
            knots = np.concatenate([np.full(DEGREE + 1, kd[0]), kd[1:-1], np.full(DEGREE + 1, kd[-1])])
            inside = np.flatnonzero((t >= kd[0]) & (t <= kd[-1]))
            dm = BSpline.design_matrix(t[inside], knots, DEGREE).tocoo()
            keep = np.arange(dm.shape[1])
            if stagger_months > 0:
                keep = keep[2:-2]
            remap = np.full(dm.shape[1], -1)
            remap[keep] = np.arange(keep.size) + ncol
            sel = remap[dm.col] >= 0
            rows.append(inside[dm.row[sel]])
            cols.append(remap[dm.col[sel]])
            vals.append(dm.data[sel])
            self.segment_cols.append(np.arange(keep.size) + ncol)
            self.knot_dates.append(adj)
            ncol += keep.size
            self.target |= (self.days >= os_) & (self.days < oe_next)
        self.B = scipy.sparse.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(t.size, ncol))
        self.target &= self.covered
        if not self.target.any():
            raise ValueError("No target days: check segments and observation coverage.")
        D = scipy.sparse.csr_matrix((1.0 / self.n_per_day[self.day_code], (self.day_code, np.arange(t.size))),
                                    shape=(self.days.size, t.size))
        self.B_daily = (D @ self.B).toarray()
        logger.info("time-spline problem: %d steps, %d target days, %d coefficients in %d segments",
                    t.size, int(self.target.sum()), ncol, len(self.segment_cols))

    def dq(self, theta):
        """Correction (cfs) at each step."""
        return self.B @ np.asarray(theta, dtype=float)


def _lag1(r):
    return float(np.corrcoef(r[:-1], r[1:])[0, 1]) if r.size > 2 else 0.0


def _gn_cov(res_data, jac_data, prior_hessian):
    """Gauss-Newton covariance with a lag-1 autocorrelation inflation."""
    n, p = jac_data.shape
    s2 = float(res_data @ res_data) / max(n - p, 1)
    rho = min(max(_lag1(res_data), 0.0), 0.95)
    infl = (1.0 + rho) / (1.0 - rho)
    return np.linalg.pinv(jac_data.T @ jac_data + prior_hessian) * s2 * infl, rho


def _gn_sd(res_data, jac_data, prior_hessian):
    cov, rho = _gn_cov(res_data, jac_data, prior_hessian)
    return np.sqrt(np.clip(np.diag(cov), 0.0, None)), rho


def fit_seasonal_correction(problem, *, prior_sd_cfs=3000.0, obs_sd=1000.0, amp_prior_sd=1.0,
                            diff_step=1e-3):
    """Two-stage penalized least-squares fit of the seasonal correction.

    Parameters
    ----------
    problem : SeasonalProblem
    prior_sd_cfs : float
        Prior std of each free shape coefficient (cfs), centered on zero.
    obs_sd : float
        Nominal daily-mean EC error (uS/cm) used to scale residuals against
        the priors.
    amp_prior_sd : float
        Prior std of each year multiplier, centered on one.
    diff_step : float
        Relative finite-difference step for the Jacobian.

    Returns
    -------
    dict
        ``theta``, ``theta_sd``, ``theta_cov``, ``amps``, ``amps_sd``, ``dq``
        (Series, cfs), ``ec_before``, ``ec_after`` (Series, uS/cm), ``rho``
        (lag-1 autocorrelation of stage-2 daily residuals) and the two
        ``least_squares`` results.
    """
    p = problem
    n_th, n_yr = p.n_shape, len(p.years)
    ones = np.ones(n_yr)

    def res_shape(theta):
        r = p.residual_daily(p.dq(theta, ones)) / obs_sd
        return np.concatenate([r, theta / prior_sd_cfs])

    r1 = scipy.optimize.least_squares(res_shape, np.zeros(n_th), method="trf", x_scale="jac",
                                      diff_step=diff_step)
    theta = r1.x
    logger.info("seasonal stage 1 (shape): nfev=%d cost=%.6g", r1.nfev, r1.cost)

    def res_amp(amps):
        r = p.residual_daily(p.dq(theta, amps)) / obs_sd
        return np.concatenate([r, (amps - 1.0) / amp_prior_sd])

    r2 = scipy.optimize.least_squares(res_amp, ones.copy(), method="trf", x_scale="jac",
                                      diff_step=diff_step)
    amps = r2.x
    logger.info("seasonal stage 2 (amplitudes): nfev=%d cost=%.6g", r2.nfev, r2.cost)

    n_d = int(p.target.sum())
    theta_cov, _ = _gn_cov(r1.fun[:n_d] * obs_sd, r1.jac[:n_d] * obs_sd,
                           np.eye(n_th) * (obs_sd / prior_sd_cfs) ** 2)
    theta_sd = np.sqrt(np.clip(np.diag(theta_cov), 0.0, None))
    amps_sd, rho = _gn_sd(r2.fun[:n_d] * obs_sd, r2.jac[:n_d] * obs_sd,
                          np.eye(n_yr) * (obs_sd / amp_prior_sd) ** 2)

    dq = p.dq(theta, amps)
    return {
        "theta": theta, "theta_sd": theta_sd, "theta_cov": theta_cov, "amps": amps, "amps_sd": amps_sd,
        "rho": rho,
        "dq": pd.Series(dq, index=p.index, name="dq"),
        "ec_before": pd.Series(p.ec(np.zeros_like(dq)), index=p.index, name="ec_before"),
        "ec_after": pd.Series(p.ec(dq), index=p.index, name="ec_after"),
        "stage1": r1, "stage2": r2,
    }


def fit_time_spline(problem, *, prior_sd_cfs=3000.0, smooth_sd_cfs=None, obs_sd=1000.0, diff_step=1e-3,
                    memory_days=None, theta0=None):
    """Penalized least-squares fit of a :class:`TimeSplineProblem`.

    Parameters
    ----------
    problem : TimeSplineProblem
    prior_sd_cfs : float
        Prior std of each coefficient (cfs), centered on zero.
    smooth_sd_cfs : float or None
        Prior std of second differences of successive coefficients within a
        segment (cfs); None applies no smoothness prior.
    obs_sd : float
        Nominal daily-mean EC error (uS/cm) scaling residuals against priors.
    diff_step : float
        Relative finite-difference step for the Jacobian.
    memory_days : float or None
        If given, a coefficient is assumed to affect daily EC only from the start
        of its support to ``memory_days`` after its end (g-model memory). The
        banded Jacobian is then finite-differenced with grouped columns, a few
        forward runs per iteration instead of one per coefficient. None uses the
        dense Jacobian.
    theta0 : array-like or None
        Starting coefficients; None starts from zero.

    Returns
    -------
    dict
        ``theta``, ``theta_sd``, ``dq`` (Series, cfs), ``dq_sd_daily``
        (Series, cfs, daily means), ``ec_before``, ``ec_after`` (Series,
        uS/cm), ``rho`` and the ``least_squares`` result.
    """
    p = problem
    n = p.B.shape[1]
    D2 = np.zeros((0, n))
    if smooth_sd_cfs is not None:
        blocks = []
        for cols in p.segment_cols:
            if cols.size >= 3:
                d = np.zeros((cols.size - 2, n))
                d[:, cols] = np.diff(np.eye(cols.size), 2, axis=0)
                blocks.append(d)
        if blocks:
            D2 = np.vstack(blocks)

    def res(theta):
        r = p.residual_daily(p.dq(theta)) / obs_sd
        parts = [r, theta / prior_sd_cfs]
        if D2.shape[0]:
            parts.append(D2 @ theta / smooth_sd_cfs)
        return np.concatenate(parts)

    x0 = np.zeros(n) if theta0 is None else np.asarray(theta0, dtype=float)
    sparsity = None
    if memory_days is not None:
        target_days = np.flatnonzero(p.target)
        nz = p.B_daily != 0.0
        J = scipy.sparse.lil_matrix((target_days.size + n + D2.shape[0], n), dtype=bool)
        for j in range(n):
            d = np.flatnonzero(nz[:, j])
            if d.size:
                J[np.flatnonzero((target_days >= d[0]) & (target_days <= d[-1] + memory_days)), j] = True
        J[target_days.size + np.arange(n), np.arange(n)] = True
        if D2.shape[0]:
            rr, cc = np.nonzero(D2)
            J[target_days.size + n + rr, cc] = True
        sparsity = J.tocsr()

    r = scipy.optimize.least_squares(res, x0, method="trf", x_scale="jac", diff_step=diff_step,
                                     jac_sparsity=sparsity)
    logger.info("time-spline fit: nfev=%d njev=%s cost=%.6g success=%s", r.nfev, r.njev, r.cost, r.success)

    n_d = int(p.target.sum())
    hess = np.eye(n) * (obs_sd / prior_sd_cfs) ** 2
    if D2.shape[0]:
        hess = hess + D2.T @ D2 * (obs_sd / smooth_sd_cfs) ** 2
    jac = r.jac.toarray() if scipy.sparse.issparse(r.jac) else r.jac
    cov, rho = _gn_cov(r.fun[:n_d] * obs_sd, jac[:n_d] * obs_sd, hess)
    dq_sd_daily = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", p.B_daily, cov, p.B_daily), 0.0, None))

    dq = p.dq(r.x)
    return {
        "theta": r.x, "theta_sd": np.sqrt(np.clip(np.diag(cov), 0.0, None)), "rho": rho,
        "dq": pd.Series(dq, index=p.index, name="dq"),
        "dq_sd_daily": pd.Series(dq_sd_daily, index=p.days, name="dq_sd"),
        "ec_before": pd.Series(p.ec(np.zeros_like(dq)), index=p.index, name="ec_before"),
        "ec_after": pd.Series(p.ec(dq), index=p.index, name="ec_after"),
        "result": r,
    }
