"""Least-squares fitting of the ssgam tide model (see :mod:`mrzecest.ssgam`).

Free parameters: ``beta_log10``, ``log c``, the spline log decrements ``phi``
and the stage taps (km), plus optionally the tidal-energy exponents ``kappa``
(intrusion length uses ``G (E/E_ref)**-kappa``) and ``gamma`` (displacement
scaled by ``(E/E_ref)**-gamma``). Fixed: ``area_coef``, ``g0``,
``x2_exponent`` (b), ``x_station_km``, ``g_ref``, ``anchor_ec``, ``sb``,
``energy_ref``, the memory-law exponent ``memory_gamma`` and the knot vector.
The fit runs in two stages: the profile alone with the warm-start coordinate,
then all free parameters jointly. :func:`fit_ssgam_multi` does the same for
several stations sharing one flow chain, intrusion length and profile.
"""

import logging
import time

import numpy as np
import pandas as pd
import scipy.optimize

from mrzecest.ec_boundary import build_common_features
from mrzecest.ec_boundary_fit import touchup_error_weights
from mrzecest.ssgam import (
    MEMORY_GAMMA_DEFAULT, PAD, TIDE_MODEL, basis_at, coefs_from_phi, kernel_args, log_anchor_target,
    phi_from_coefs, profile_bounds, ssgam_g, ssgam_kernel, validate_ssgam_model,
)

logger = logging.getLogger(__name__)

NONFINITE_RESIDUAL = 1.0e6
LOGC_BOUNDS = (np.log(5.0), np.log(1000.0))
PHI_BOUNDS = (-15.0, 6.0)
TAP_BOUNDS = (-30.0, 30.0)


def initial_x2_scale(g, obs, index, *, x_station_km, x2_exponent, g_ref, anchor_ec, band=(0.75, 1.33)):
    """``c`` such that ``L(G*) = x_station_km``, where G* is the median daily G on
    days whose daily-mean observed EC lies within ``band`` times ``anchor_ec``."""
    d = pd.DataFrame({"g": g, "obs": obs}, index=index).resample("D").mean().dropna()
    sel = d["obs"].between(anchor_ec * band[0], anchor_ec * band[1])
    if sel.sum() < 10:
        raise ValueError(f"Only {int(sel.sum())} days with daily-mean EC near anchor_ec={anchor_ec}")
    g_star = float(d.loc[sel, "g"].median())
    return x_station_km / (g_star / g_ref) ** x2_exponent


def quantile_knots(r, n_basis, degree=3, pad_frac=0.02):
    """Clamped knot vector: boundaries at the (padded) range of ``r``, interior knots at quantiles."""
    n_interior = n_basis - degree - 1
    if n_interior < 0:
        raise ValueError(f"n_basis must be >= degree + 1 = {degree + 1}")
    lo, hi = float(np.min(r)), float(np.max(r))
    span = hi - lo
    lo, hi = lo - pad_frac * span, hi + pad_frac * span
    interior = np.quantile(r, np.linspace(0.0, 1.0, n_interior + 2)[1:-1])
    return np.concatenate([np.full(degree + 1, lo), interior, np.full(degree + 1, hi)])


def initial_phi(r, obs, sb, knots, degree, floor=10.0, ocean_ec=None):
    """Log decrements from an unconstrained log-scale spline fit, projected to monotone.

    With ``ocean_ec`` the target is the ``f`` that :func:`mrzecest.ssgam.profile_ec`
    maps to ``obs`` (observations near the ceiling are capped at 98% of it).
    """
    lo, hi = profile_bounds(knots, degree)
    B = basis_at(np.clip(r, lo, hi), knots, degree)
    excess = np.maximum(obs - sb, floor)
    if ocean_ec is None:
        y = np.log(excess)
    else:
        so = float(ocean_ec) - sb
        y = -np.log(1.0 / np.minimum(excess, 0.98 * so) - 1.0 / so)
    theta, *_ = np.linalg.lstsq(B, y, rcond=None)
    return np.log(np.maximum(-np.diff(theta), 1e-3))


def fit_ssgam(seed, ndo, elev, ec_obs, *, start, end, x2_exponent, n_basis=7, x_station_km=54.0,
              g_ref=1.0e4, anchor_ec=2640.0, sb=200.0, beta_bounds=(9.5, 11.5), error_model=None,
              curvature_penalty=0.0, fit_energy_g=False, fit_energy_xi=False, energy_ref=None,
              kappa_bounds=(-1.0, 2.0), gamma_bounds=(-0.5, 1.0), memory_gamma=None):
    """Fit an ssgam model by weighted least squares on the EC scale.

    Parameters
    ----------
    seed : dict
        Warm start. A ``dsg`` model dict (taps in km; sign flipped to the
        ssgam convention; ``c``, knots and profile initialized from data) or an
        ``ssgam`` model dict with the same ``x2_exponent``, ``n_basis`` and
        ``x_station_km``.
        Supplies ``filter_setup``, ``area_coef`` (held fixed), ``g0`` and
        ``beta_log10``.
    ndo, elev, ec_obs : pandas.Series or pandas.DataFrame
        Regular 15-min (or hourly) NDO (cfs), stage (ft) and observed EC
        (uS/cm, NaN where missing).
    start, end : timestamp-like
        Calibration window.
    x2_exponent : float
        Fixed ``b`` in ``L = c (G/g_ref)**b``; must be negative.
    n_basis : int, default 7
        Number of cubic B-spline basis functions.
    x_station_km, g_ref, anchor_ec, sb : float
        Station distance, reference flow, anchor EC at ``r = 1`` and fresh
        end-member EC.
    beta_bounds : tuple of float
        Bounds on ``beta_log10``.
    error_model : tuple of float or None
        ``(sigma_abs, rel)`` for :func:`touchup_error_weights`; None gives
        equal weights.
    curvature_penalty : float, default 0
        Weight on squared second differences of the spline coefficients,
        per observation, in squared (weighted) residual units.
    fit_energy_g, fit_energy_xi : bool, default False
        Fit the tidal-energy exponents ``kappa`` (intrusion length uses
        ``G (E/E_ref)**-kappa``) and ``gamma`` (displacement scaled by
        ``(E/E_ref)**-gamma``) in the joint stage. Each starts from the seed's
        value (0 for a dsg seed); False holds it there.
    energy_ref : float or None
        Reference tidal energy (ft^2). None uses the seed's value when it has a
        nonzero exponent, otherwise the May-Oct median over the fit window.
    kappa_bounds, gamma_bounds : tuple of float
        Bounds on ``kappa`` and ``gamma``.
    memory_gamma : float or None
        Fixed memory-law exponent of ``G`` (see :mod:`mrzecest.memory_law`): 1 is
        the g-model, 0 Monismith's prismatic law. None uses the seed's value for an
        ssgam seed, otherwise 1.

    Returns
    -------
    model : dict
        Validated ssgam model dict.
    result : scipy.optimize.OptimizeResult
        Result of the joint (second) stage.
    """
    if not x2_exponent < 0.0:
        raise ValueError(f"x2_exponent must be < 0, got {x2_exponent}")
    degree = 3
    t_start = time.perf_counter()
    ctx = build_common_features(ndo=ndo, elev=elev, filter_setup=seed["filter_setup"], pad=PAD,
                                start=start, end=end)
    idx = ctx["eval_index"]
    Z = ctx["Z"].to_numpy(dtype=float)
    energy_s = ctx["energy"].squeeze()
    energy = energy_s.to_numpy(dtype=float)
    obs = ec_obs.squeeze().reindex(idx).to_numpy(dtype=float)
    mask = np.isfinite(obs)
    if not mask.any():
        raise ValueError("No finite observations on the fit window.")
    obs_m = obs[mask]
    w = np.ones_like(obs_m) if error_model is None else touchup_error_weights(obs_m, sb, *error_model)

    area_coef = float(seed["area_coef"])
    g0 = float(seed.get("g0", 5000.0))
    if memory_gamma is None:
        memory_gamma = (float(seed.get("memory_gamma", MEMORY_GAMMA_DEFAULT))
                        if seed["tide_model"] == TIDE_MODEL else MEMORY_GAMMA_DEFAULT)
    memory_gamma = float(memory_gamma)
    g_cache = {}

    def g_for(beta):
        if beta not in g_cache:
            if len(g_cache) >= 4:
                g_cache.pop(next(iter(g_cache)))
            g_cache[beta] = ssgam_g(ctx, beta, area_coef, g0, memory_gamma=memory_gamma,
                                    x2_exponent=x2_exponent, g_ref=g_ref)[0]
        return g_cache[beta]

    beta0 = float(seed["beta_log10"])
    is_ssgam_seed = seed["tide_model"] == TIDE_MODEL
    kappa0 = float(seed.get("energy_g_exponent", 0.0)) if is_ssgam_seed else 0.0
    gamma0 = float(seed.get("energy_xi_exponent", 0.0)) if is_ssgam_seed else 0.0
    if energy_ref is None:
        if kappa0 != 0.0 or gamma0 != 0.0:
            energy_ref = float(seed["energy_ref"])
        else:
            energy_ref = float(energy_s[(energy_s.index.month >= 5) & (energy_s.index.month <= 10)].median())
    if not energy_ref > 0.0:
        raise ValueError(f"energy_ref must be > 0, got {energy_ref}")
    if seed["tide_model"] == "dsg":
        taps0 = -np.asarray(seed["afilt"], dtype=float)
        g_seed = g_for(beta0)
        c0 = initial_x2_scale(g_seed, obs, idx, x_station_km=x_station_km, x2_exponent=x2_exponent,
                              g_ref=g_ref, anchor_ec=anchor_ec)
        L0 = c0 * (g_seed / g_ref) ** x2_exponent
        r0 = ((x_station_km - Z @ taps0) / L0)[mask]
        knots = quantile_knots(r0, n_basis, degree)
        phi0 = initial_phi(r0, obs_m, sb, knots, degree)
    elif seed["tide_model"] == TIDE_MODEL:
        if float(seed["x2_exponent"]) != x2_exponent or len(seed["coefs"]) != n_basis:
            raise ValueError("ssgam seed must have the requested x2_exponent and n_basis")
        if float(seed["x_station_km"]) != x_station_km:
            raise ValueError(f"ssgam seed x_station_km={seed['x_station_km']} != {x_station_km}; "
                             "move it with mrzecest.ssgam.rescale_station first")
        if seed.get("stations") or seed.get("ocean_ec") is not None:
            raise ValueError("fit_ssgam fits single-station models without ocean_ec; use fit_ssgam_multi")
        taps0 = np.asarray(seed["afilt"], dtype=float)
        c0 = float(seed["x2_scale_km"])
        knots = np.asarray(seed["knots"], dtype=float)
        phi0 = phi_from_coefs(seed["coefs"])
    else:
        raise ValueError(f"seed tide_model must be 'dsg' or {TIDE_MODEL!r}, got {seed['tide_model']!r}")

    lo_r, hi_r = profile_bounds(knots, degree)
    if not lo_r < 1.0 < hi_r:
        raise ValueError(f"anchor r=1 outside warm-start knot range [{lo_r:.3f}, {hi_r:.3f}]")
    b_at_1 = basis_at(1.0, knots, degree)[0]
    log_anchor = np.log(anchor_ec - sb)
    n_phi = n_basis - 1
    i_phi = 4
    i_tap = i_phi + n_phi
    D2 = np.diff(np.eye(n_basis), 2, axis=0)
    pen = np.sqrt(curvature_penalty * mask.sum())
    fixed = dict(x_station_km=x_station_km, x2_exponent=x2_exponent, g_ref=g_ref, sb=sb, knots=knots,
                 spline_degree=degree, energy=energy, energy_ref=energy_ref)

    def predict(v):
        coefs = coefs_from_phi(v[i_phi:i_tap], b_at_1, log_anchor)
        ec, _, _ = ssgam_kernel(g_for(float(v[0])), Z @ v[i_tap:], x2_scale_km=np.exp(v[1]),
                                energy_g_exponent=float(v[2]), energy_xi_exponent=float(v[3]),
                                coefs=coefs, **fixed)
        return ec, coefs

    def residual(v):
        ec, coefs = predict(v)
        res = (ec[mask] - obs_m) * w
        res[~np.isfinite(res)] = NONFINITE_RESIDUAL
        if curvature_penalty > 0.0:
            res = np.concatenate([res, pen * (D2 @ coefs)])
        return res

    n_tap = Z.shape[1]
    v0 = np.concatenate([[beta0, np.log(c0), kappa0, gamma0], phi0, taps0])
    lo = np.concatenate([[beta_bounds[0], LOGC_BOUNDS[0], kappa_bounds[0], gamma_bounds[0]],
                         np.full(n_phi, PHI_BOUNDS[0]), np.full(n_tap, TAP_BOUNDS[0])])
    hi = np.concatenate([[beta_bounds[1], LOGC_BOUNDS[1], kappa_bounds[1], gamma_bounds[1]],
                         np.full(n_phi, PHI_BOUNDS[1]), np.full(n_tap, TAP_BOUNDS[1])])
    v0 = np.clip(v0, lo, hi)

    def solve(v_start, free):
        def embed(u):
            x = v_start.copy()
            x[free] = u
            return x
        res = scipy.optimize.least_squares(lambda u: residual(embed(u)), v_start[free],
                                           bounds=(lo[free], hi[free]), method="trf", x_scale="jac")
        return embed(res.x), res

    rms = lambda v: float(np.sqrt(np.mean(((predict(v)[0][mask] - obs_m) * w) ** 2)))
    logger.info("ssgam warm start: c=%.4g km knots=[%.3f, %.3f] weighted rms=%.4g",
                c0, lo_r, hi_r, rms(v0))
    free_profile = np.zeros(v0.size, dtype=bool)
    free_profile[i_phi:i_tap] = True
    v1, res1 = solve(v0, free_profile)
    logger.info("ssgam stage 1 (profile): nfev=%d weighted rms=%.4g", res1.nfev, rms(v1))
    free_joint = np.ones(v0.size, dtype=bool)
    free_joint[2] = fit_energy_g
    free_joint[3] = fit_energy_xi
    v2, result = solve(v1, free_joint)
    logger.info("ssgam stage 2 (joint): success=%s nfev=%d weighted rms=%.4g kappa=%.3g gamma=%.3g "
                "memory_gamma=%g elapsed=%.0fs", result.success, result.nfev, rms(v2), v2[2], v2[3],
                memory_gamma, time.perf_counter() - t_start)
    result.x = v2

    model = {
        "tide_model": TIDE_MODEL,
        "sb": float(sb),
        "area_coef": area_coef,
        "beta_log10": float(v2[0]),
        "g0": g0,
        "memory_gamma": memory_gamma,
        "filter_setup": dict(seed["filter_setup"]),
        "afilt": [float(a) for a in v2[i_tap:]],
        "x_station_km": float(x_station_km),
        "x2_exponent": float(x2_exponent),
        "x2_scale_km": float(np.exp(v2[1])),
        "g_ref": float(g_ref),
        "anchor_ec": float(anchor_ec),
        "spline_degree": degree,
        "knots": [float(k) for k in knots],
        "coefs": [float(c) for c in coefs_from_phi(v2[i_phi:i_tap], b_at_1, log_anchor)],
        "energy_ref": float(energy_ref),
        "energy_g_exponent": float(v2[2]),
        "energy_xi_exponent": float(v2[3]),
    }
    validate_ssgam_model(model)
    return model, result


def fit_ssgam_multi(seed, ndo, elev, ec_obs, *, start, end, x_prior, reference_station="mrz",
                    station_scale=None, ocean_ec=None, n_basis=7, beta_bounds=(9.5, 11.5), fit_x=True,
                    fit_energy_g=False, fit_energy_xi=False, kappa_bounds=(-1.0, 2.0),
                    gamma_bounds=(-0.5, 1.0)):
    """Joint least-squares fit of a multi-station ssgam model.

    The flow chain, intrusion length ``L``, profile ``f`` and energy terms are
    shared; each station has its own distance ``x_s`` and stage taps, all driven
    by the same stage. The reference station's distance is held at the seed's
    ``x_station_km``; the others are fitted with a Gaussian prior or held at it.
    Knots are placed on the pooled warm-start ``r`` of all stations. The fit runs
    in two stages like :func:`fit_ssgam`: profile only, then jointly.

    Parameters
    ----------
    seed : dict
        Single-station ssgam model at the reference station (e.g. AFTERSYM). Supplies
        ``filter_setup``, ``area_coef``, ``g0``, ``x2_exponent``, ``g_ref``, ``sb``,
        ``anchor_ec`` and ``energy_ref`` (held fixed) and warm starts for ``beta_log10``,
        ``c``, ``kappa``, ``gamma`` and the taps. Every other station's taps start from
        the reference taps.
    ndo, elev : pandas.Series or pandas.DataFrame
        As for :func:`fit_ssgam`.
    ec_obs : dict of str to pandas.Series
        Observed EC (uS/cm, NaN where missing) keyed by station name; must include
        ``reference_station``.
    start, end : timestamp-like
        Calibration window.
    x_prior : dict of str to tuple of float
        ``(mean_km, sd_km)`` for every non-reference station; the mean is the warm start.
        The prior's residual is scaled by the stage-1 weighted rms, so against 15-min
        data it is weak; use ``fit_x=False`` to hold the distances.
    reference_station : str, default "mrz"
    station_scale : dict of str to float, optional
        Residual scale (uS/cm) for every station; station ``s`` residuals are multiplied
        by ``scale[reference] / scale[s]``. None weights stations equally.
    ocean_ec : float, optional
        Saline ceiling (uS/cm), see :func:`mrzecest.ssgam.profile_ec`. None: no ceiling.
    n_basis : int, default 7
    beta_bounds : tuple of float
    fit_x : bool, default True
        False holds the non-reference distances at their prior means.
    fit_energy_g, fit_energy_xi : bool, default False
        Fit ``kappa`` and ``gamma`` (from the seed's values); the seed must carry
        energy terms if either is True.
    kappa_bounds, gamma_bounds : tuple of float

    Returns
    -------
    model : dict
        Validated multi-station ssgam model dict.
    result : scipy.optimize.OptimizeResult
        Result of the joint (second) stage.
    """
    if seed["tide_model"] != TIDE_MODEL or seed.get("stations") or seed.get("ocean_ec") is not None:
        raise ValueError("seed must be a single-station ssgam model without ocean_ec")
    if float(seed.get("memory_gamma", MEMORY_GAMMA_DEFAULT)) != MEMORY_GAMMA_DEFAULT:
        raise ValueError("fit_ssgam_multi supports only the g-model memory law (memory_gamma = 1)")
    if reference_station not in ec_obs:
        raise ValueError(f"ec_obs has no reference station {reference_station!r}")
    others = [s for s in ec_obs if s != reference_station]
    if not others:
        raise ValueError("ec_obs needs at least one station besides the reference")
    missing = [s for s in others if s not in x_prior]
    if missing:
        raise ValueError(f"x_prior missing stations: {missing}")
    prior_mu = np.array([float(x_prior[s][0]) for s in others])
    prior_sd = np.array([float(x_prior[s][1]) for s in others])
    if not ((prior_mu > 0.0).all() and (prior_sd > 0.0).all()):
        raise ValueError(f"x_prior means and sds must be > 0, got {x_prior}")
    stations = [reference_station] + others
    if station_scale is None:
        station_scale = dict.fromkeys(stations, 1.0)
    missing = [s for s in stations if s not in station_scale]
    if missing:
        raise ValueError(f"station_scale missing stations: {missing}")
    weight = {s: float(station_scale[reference_station]) / float(station_scale[s]) for s in stations}
    kappa0 = float(seed.get("energy_g_exponent", 0.0))
    gamma0 = float(seed.get("energy_xi_exponent", 0.0))
    if (fit_energy_g or fit_energy_xi) and kappa0 == 0.0 and gamma0 == 0.0:
        raise ValueError("seed has no energy terms (energy_ref undefined); fit them with fit_ssgam first")

    degree = 3
    t_start = time.perf_counter()
    ctx = build_common_features(ndo=ndo, elev=elev, filter_setup=seed["filter_setup"], pad=PAD,
                                start=start, end=end)
    idx = ctx["eval_index"]
    Z = ctx["Z"].to_numpy(dtype=float)
    energy = ctx["energy"].squeeze().to_numpy(dtype=float)
    masks, obs = {}, {}
    for s in stations:
        o = ec_obs[s].squeeze().reindex(idx).to_numpy(dtype=float)
        masks[s] = np.isfinite(o)
        if not masks[s].any():
            raise ValueError(f"No finite observations for station {s!r} on the fit window.")
        obs[s] = o[masks[s]]

    area_coef, g0 = float(seed["area_coef"]), float(seed["g0"])
    energy_ref = float(seed.get("energy_ref", 1.0))
    g_cache = {}

    def g_for(beta):
        if beta not in g_cache:
            if len(g_cache) >= 4:
                g_cache.pop(next(iter(g_cache)))
            g_cache[beta] = ssgam_g(ctx, beta, area_coef, g0)[0]
        return g_cache[beta]

    sb, anchor_ec = float(seed["sb"]), float(seed["anchor_ec"])
    x_ref = float(seed["x_station_km"])
    beta0 = float(seed["beta_log10"])
    taps0 = np.asarray(seed["afilt"], dtype=float)
    kw_seed = kernel_args(seed)
    r_pool, y_pool = [], []
    for s, x in zip(stations, [x_ref, *prior_mu]):
        _, r, _ = ssgam_kernel(g_for(beta0), Z @ taps0, energy=energy, **dict(kw_seed, x_station_km=x))
        r_pool.append(r[masks[s]])
        y_pool.append(obs[s])
    r_pool, y_pool = np.concatenate(r_pool), np.concatenate(y_pool)
    knots = quantile_knots(r_pool, n_basis, degree)
    lo_r, hi_r = profile_bounds(knots, degree)
    if not lo_r < 1.0 < hi_r:
        raise ValueError(f"anchor r=1 outside pooled knot range [{lo_r:.3f}, {hi_r:.3f}]")
    phi0 = initial_phi(r_pool, y_pool, sb, knots, degree, ocean_ec=ocean_ec)
    b_at_1 = basis_at(1.0, knots, degree)[0]
    log_anchor = log_anchor_target(anchor_ec, sb, ocean_ec)

    n_phi, n_tap = n_basis - 1, Z.shape[1]
    i_phi = 4
    i_tap = i_phi + n_phi
    i_st = i_tap + n_tap
    blk = 1 + n_tap
    j_x = np.array([i_st + k * blk for k in range(len(others))])
    v0 = np.concatenate([[beta0, np.log(float(seed["x2_scale_km"])), kappa0, gamma0], phi0, taps0]
                        + [np.concatenate([[mu], taps0]) for mu in prior_mu])
    lo = np.concatenate([[beta_bounds[0], LOGC_BOUNDS[0], kappa_bounds[0], gamma_bounds[0]],
                         np.full(n_phi, PHI_BOUNDS[0]), np.full(n_tap, TAP_BOUNDS[0])]
                        + [np.concatenate([[max(1e-3, mu - 5.0 * sd)], np.full(n_tap, TAP_BOUNDS[0])])
                           for mu, sd in zip(prior_mu, prior_sd)])
    hi = np.concatenate([[beta_bounds[1], LOGC_BOUNDS[1], kappa_bounds[1], gamma_bounds[1]],
                         np.full(n_phi, PHI_BOUNDS[1]), np.full(n_tap, TAP_BOUNDS[1])]
                        + [np.concatenate([[mu + 5.0 * sd], np.full(n_tap, TAP_BOUNDS[1])])
                           for mu, sd in zip(prior_mu, prior_sd)])
    v0 = np.clip(v0, lo, hi)
    fixed = dict(x2_exponent=float(seed["x2_exponent"]), g_ref=float(seed["g_ref"]), sb=sb, knots=knots,
                 spline_degree=degree, energy=energy, energy_ref=energy_ref, ocean_ec=ocean_ec)

    def geometry(v):
        geo = {reference_station: (x_ref, v[i_tap:i_st])}
        for k, s in enumerate(others):
            geo[s] = (float(v[j_x[k]]), v[j_x[k] + 1:j_x[k] + blk])
        return geo

    def predict(v):
        coefs = coefs_from_phi(v[i_phi:i_tap], b_at_1, log_anchor)
        g = g_for(float(v[0]))
        ec = {s: ssgam_kernel(g, Z @ taps, x_station_km=x, x2_scale_km=np.exp(v[1]),
                              energy_g_exponent=float(v[2]), energy_xi_exponent=float(v[3]),
                              coefs=coefs, **fixed)[0]
              for s, (x, taps) in geometry(v).items()}
        return ec, coefs

    def data_residual(v):
        ec, _ = predict(v)
        res = np.concatenate([(ec[s][masks[s]] - obs[s]) * weight[s] for s in stations])
        res[~np.isfinite(res)] = NONFINITE_RESIDUAL
        return res

    def station_rms(v):
        ec, _ = predict(v)
        return {s: round(float(np.sqrt(np.mean((ec[s][masks[s]] - obs[s]) ** 2))), 1) for s in stations}

    def solve(v_start, free, sigma):
        def embed(u):
            x = v_start.copy()
            x[free] = u
            return x

        def residual(u):
            v = embed(u)
            return np.concatenate([data_residual(v), sigma * (v[j_x] - prior_mu) / prior_sd])

        res = scipy.optimize.least_squares(residual, v_start[free], bounds=(lo[free], hi[free]),
                                           method="trf", x_scale="jac")
        return embed(res.x), res

    logger.info("ssgam multi warm start: stations=%s knots=[%.3f, %.3f] rms=%s",
                stations, lo_r, hi_r, station_rms(v0))
    free_profile = np.zeros(v0.size, dtype=bool)
    free_profile[i_phi:i_tap] = True
    v1, res1 = solve(v0, free_profile, 0.0)
    sigma = float(np.sqrt(np.mean(data_residual(v1) ** 2)))
    logger.info("ssgam multi stage 1 (profile): nfev=%d rms=%s prior scale=%.4g",
                res1.nfev, station_rms(v1), sigma)
    free_joint = np.ones(v0.size, dtype=bool)
    free_joint[2] = fit_energy_g
    free_joint[3] = fit_energy_xi
    free_joint[j_x] = fit_x
    v2, result = solve(v1, free_joint, sigma)
    geo = geometry(v2)
    logger.info("ssgam multi stage 2 (joint): success=%s nfev=%d rms=%s x=%s kappa=%.3g gamma=%.3g "
                "elapsed=%.0fs", result.success, result.nfev, station_rms(v2),
                {s: round(x, 2) for s, (x, _) in geo.items()}, v2[2], v2[3], time.perf_counter() - t_start)
    result.x = v2

    model = {
        "tide_model": TIDE_MODEL,
        "sb": sb,
        "area_coef": area_coef,
        "beta_log10": float(v2[0]),
        "g0": g0,
        "filter_setup": dict(seed["filter_setup"]),
        "afilt": [float(a) for a in geo[reference_station][1]],
        "x_station_km": x_ref,
        "x2_exponent": float(seed["x2_exponent"]),
        "x2_scale_km": float(np.exp(v2[1])),
        "g_ref": float(seed["g_ref"]),
        "anchor_ec": anchor_ec,
        "spline_degree": degree,
        "knots": [float(k) for k in knots],
        "coefs": [float(c) for c in coefs_from_phi(v2[i_phi:i_tap], b_at_1, log_anchor)],
        "energy_ref": energy_ref,
        "energy_g_exponent": float(v2[2]),
        "energy_xi_exponent": float(v2[3]),
        "reference_station": reference_station,
        "stations": {s: {"x_station_km": geo[s][0], "afilt": [float(a) for a in geo[s][1]]} for s in others},
    }
    if ocean_ec is not None:
        model["ocean_ec"] = float(ocean_ec)
    validate_ssgam_model(model)
    return model, result
