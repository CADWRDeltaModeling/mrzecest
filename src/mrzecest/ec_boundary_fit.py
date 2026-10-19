"""Estimate the Martinez EC model using the
conditional optimization approach in the 2001 Annual Report Chapter 11.
An outer, generic optimization searches over beta (time scale)
parameter of gmodel and npow, the power "npow" sometimes called
a "shape factor". The npow has been generalized to include an npow
and and npow_tide for the part that multiplies the tide.
Conditional on those variables, the rest of the fit can
be performed using Generalized Linearized Models,
which are appropriate given the log link and non-normal errors.

As a side note, the fit will by definition always be worse than
least squares if the basis of comparison is also squared squared
error. The point in the 2001 article is that this is a poor basis
of comparison for this variable.

"""

import pandas as pd
import numpy as np
from types import SimpleNamespace
from vtools import *
import matplotlib.pyplot as plt
from mrzecest.fitting_util import parse_config, validate_fit_config, validate_model
from mrzecest.ec_boundary import (
    gcalc,
    ndo_mod,
    ec_kernel,
    ec_kernel_dsg,
    _sigmoid,
    _g_threshold_from_ec,
    _front_weight,
    build_common_features,
)
import statsmodels.api as sm
from statsmodels.genmod.families.links import Log
from statsmodels.genmod.families import Gamma
import scipy
import scipy.optimize
from scipy.stats import norm
import logging
import time
import warnings
logger = logging.getLogger(__name__)


calls = 0

# Warm-start cache for the inner Gamma GLM's IRLS fit (statsmodels start_params).
# Keyed "base"/"final" for outer_fit's two _fit_glm_given_g calls (g_base pass and
# stratification-corrected final pass), which are similar-but-distinct problems.
# Reset at the top of each fit_mrz_ecest() call so unrelated fits (e.g. successive
# calls in a sweep script) don't warm-start from an unrelated previous fit.
_warm_start = {"base": None, "final": None}

# Log-once flag for the inner GLM's weight_power effective-sample-size message
# (see _fit_glm_given_g): weight_power and the fitted-row mask barely change
# across an outer optimization's many inner GLM fits, so logging this every
# call is repetitive -- log it once per fit_mrz_ecest() run instead. Reset
# alongside _warm_start.
_logged_ess = {"weight_power": False}


def glm_var_weights(y_frac, ec_obs, sb, weight_power=0.0, ec_abs_floor=0.0):
    """Inner Gamma-GLM ``var_weights``.

    ``y_frac**weight_power`` (high-EC up-weighting), times, when
    ``ec_abs_floor`` > 0, ``m**2 / (m**2 + ec_abs_floor**2)`` with
    ``m = ec_obs - sb``. The second factor turns the Gamma's purely relative
    error into relative-plus-absolute: near ``sb`` the error is roughly
    constant in EC units (instrument precision and unknown river end-member),
    so near-floor observations stop dominating the deviance.

    Parameters
    ----------
    y_frac : array-like
        Fitted response ``(ec_obs - sb) / (so - sb)``.
    ec_obs : array-like
        Observed EC (uS/cm) on the same rows, already clipped above ``sb``.
    sb : float
        Fresh end-member EC (uS/cm).
    weight_power : float
        Exponent on ``y_frac``; 0 gives unit weights.
    ec_abs_floor : float
        EC excess over ``sb`` (uS/cm) at which absolute and relative error are
        equal; 0 disables the factor.

    Returns
    -------
    numpy.ndarray
    """
    if ec_abs_floor < 0.0:
        raise ValueError(f"ec_abs_floor must be >= 0, got {ec_abs_floor}")
    w = np.power(np.asarray(y_frac, dtype=float), float(weight_power))
    if ec_abs_floor > 0.0:
        m2 = (np.asarray(ec_obs, dtype=float) - float(sb)) ** 2
        w = w * m2 / (m2 + float(ec_abs_floor) ** 2)
    return w


def effective_sample_size(weights):
    """Kish effective sample size for a set of case weights on squared error.

    ``ess = (sum(w))**2 / sum(w**2)``. Equals ``len(weights)`` for uniform
    weights and drops toward 0 as the weight mass concentrates onto a small
    subset of observations. Use this to sanity-check a weighting scheme
    (e.g. ``inner.weight_power`` or ``touchup_weight_power``) before trusting
    it: if a handful of extreme points end up carrying most of the weight,
    ``ess/n`` collapses and the fit is effectively driven by those few points
    -- a likely explanation for the outer-parameter instability seen when
    ``inner.weight_power=1.0`` was tried (see README).

    ``weights`` should be the weight actually multiplying each point's
    *squared*-error/deviance contribution (i.e. GLM ``var_weights``, or
    ``touchup_weight**2`` for the LS touch-up, since that weight is applied
    to the residual before squaring).
    """
    w = np.asarray(weights, dtype=float)
    s1 = float(np.sum(w))
    s2 = float(np.sum(w * w))
    if s2 <= 0.0:
        return 0.0
    return s1 * s1 / s2


def _fit_glm_given_g(g, data, npow, sb, so, *, fix_b0: bool, b0_value: float, g_thr_tide: float, width_tide: float, weight_power: float = 0.0, ec_abs_floor: float = 0.0, start_params=None, glm_tol: float = 1e-4):
    """Fit inner GLM conditional on g (and data z-columns).

    Parameters
    ----------
    ec_abs_floor : float, default 0.0
        Absolute-EC error floor (uS/cm) for the GLM weights; see
        :func:`glm_var_weights`. 0 reproduces the ``weight_power``-only weights.
    start_params : array-like, optional
        Warm-start initial parameter vector passed to statsmodels'
        ``GLM.fit(start_params=...)``, in the same order/length as the design
        matrix's columns (``["const", "gnpow", z0, ..., z{k}]`` or, if
        ``fix_b0``, without ``"const"``). IRLS still iterates to its own
        convergence criterion; this only changes where it starts from.
    glm_tol : float, default 1e-4
        IRLS convergence tolerance passed to ``GLM.fit(tol=...)``. statsmodels'
        own default (1e-8) converges the inner deviance to near machine
        precision (empirically ~26 IRLS iterations on this dataset), far
        tighter than the outer Powell optimizer's own ``tol`` (5e-3 by
        default) can even resolve. Empirically (see example/glm_call_profile.py),
        loosening to 1e-4 cuts ~7 IRLS iterations (26 -> 19, ~25% faster) while
        changing the converged deviance/params by less than 1e-9 relative --
        far below the outer optimizer's own tolerance -- so it's safe to use
        everywhere, including the final reported fit.

    Returns
    -------
    result : statsmodels GLMResults
    X_clean : pandas.DataFrame
    y_clean : pandas.Series
    preds : pandas.DataFrame  (without intercept)
    params : pandas.Series (always includes 'const')
    """
    family = sm.families.Gamma(Log())
    gnpow = g.pow(npow)
    # Bounded logistic tidal gate W(g) in [0,1]; replaces the unbounded g**npow_tide.
    gpow_tide = pd.Series(
        _sigmoid((g.to_numpy(dtype=float) - g_thr_tide) / width_tide), index=g.index
    )

    y_ec = data.ec_obs
    y_ec = y_ec.clip(lower=sb + 1.0)
    eps = 1e-6
    y = ((y_ec - sb) / (so - sb)).clip(lower=eps)

    zcols = [col for col in data.columns if col.lower().startswith("z")]
    main = 0.001 * gnpow
    lag = 0.001 * data.loc[:, zcols].mul(gpow_tide, axis=0)

    preds = pd.concat((main, lag), axis=1)
    preds.columns = ["gnpow"] + zcols

    if not g.index.equals(data.index):
        extra_in_data = data.index.difference(g.index)
        extra_in_g = g.index.difference(data.index)
        raise ValueError(
            f"g.index != data.index: "
            f"data_minus_g={len(extra_in_data)} g_minus_data={len(extra_in_g)} "
            f"first_data_minus_g={extra_in_data[0] if len(extra_in_data) else None}"
        )
    if fix_b0:
        X = preds  # no intercept column when b0 is fixed
        offset = pd.Series(float(b0_value), index=X.index)
    else:
        X = sm.add_constant(preds)
        offset = None
    Xv = X.to_numpy(dtype=float)

    if not np.isfinite(Xv).all():
        bad_row = int(np.where(~np.isfinite(Xv).all(axis=1))[0][0])
        t = X.index[bad_row]
        bad_cols = [X.columns[j] for j in np.where(~np.isfinite(Xv[bad_row]))[0]]

        # g should be a Series aligned to X.index
        gv = float(g.loc[t])

        # (optional) compute power for context; may be nan if gv invalid
        try:
            gtp = float(gv**npow)
        except Exception:
            gtp = np.nan

        raise ValueError(
            f"exog (X) contains nonfinite at {t}: cols={bad_cols}\n"
            f"  g={gv}\n"
            f"  g**npow={gtp}\n"
            f"  npow={npow}\n"
        )

    # 2) Allow y missing: drop only rows where y is NaN (or nonfinite)
    yv = y.to_numpy(dtype=float)
    y_ok = np.isfinite(
        yv
    )  # this treats NaN as missing; also drops inf if it ever occurred

    if not y_ok.any():
        raise ValueError("All y are missing/nonfinite; cannot fit.")

    X_fit = X.loc[y_ok]
    y_fit = y.loc[y_ok]

    if offset is not None:
        offset_fit = offset.loc[y_ok]
    else:
        offset_fit = None

    # High-EC weighting: var_weights = y**weight_power up-weights high-salinity points
    # so the (relative-error) Gamma deviance stops discounting the high-EC amplitude.
    # weight_power = 0 -> all weights 1 (unweighted, original behavior).
    # ec_abs_floor > 0 additionally down-weights near-sb points (see glm_var_weights).
    var_weights_fit = glm_var_weights(
        y_fit.to_numpy(dtype=float), y_ec.loc[y_ok].to_numpy(dtype=float), sb,
        weight_power=weight_power, ec_abs_floor=ec_abs_floor,
    )
    if (weight_power != 0.0 or ec_abs_floor != 0.0) and not _logged_ess["weight_power"]:
        ess = effective_sample_size(var_weights_fit)
        n = var_weights_fit.size
        logger.info(
            "GLM inner.weight_power=%.3g ec_abs_floor=%.3g: effective sample size %.1f / %d (%.1f%%)",
            weight_power, ec_abs_floor, ess, n, 100.0 * ess / n,
        )
        _logged_ess["weight_power"] = True

    mod = sm.GLM(y_fit, X_fit, family=family, offset=offset_fit, var_weights=var_weights_fit)
    if start_params is not None and len(start_params) == X_fit.shape[1]:
        try:
            # Bound the iteration count and silence the numpy/statsmodels
            # overflow/divide-by-zero warning spam for this attempt: a stale
            # warm start either converges quickly (per profiling, well under
            # this cap) or diverges, and if it diverges we want to detect that
            # and fall back to a cold start quickly rather than grinding
            # through statsmodels' full default maxiter first.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                result = mod.fit(
                    start_params=np.asarray(start_params, dtype=float),
                    tol=glm_tol, maxiter=25,
                )
            if not np.all(np.isfinite(result.params.to_numpy(dtype=float))):
                raise ValueError("Non-finite GLM params from warm-started fit")
        except ValueError:
            # Warm start can be stale relative to the new (g, offset) pair -- e.g.
            # the outer optimizer jumped to a point where the previous iterate's
            # coefficients push the linear predictor to an extreme value, blowing
            # up the Gamma/log-link mean on the very first IRLS iteration (NaN/inf
            # weights) before IRLS gets a chance to self-correct. statsmodels' own
            # cold-start initialization doesn't have this failure mode, so fall
            # back to it once before treating the point as genuinely infeasible.
            logger.warning(
                "Warm-started GLM fit diverged (stale start_params); retrying with cold start."
            )
            result = mod.fit(tol=glm_tol)
    else:
        result = mod.fit(tol=glm_tol)
    # Guard against pathological fits that technically return but are unusable.
    if not np.all(np.isfinite(result.params.to_numpy(dtype=float))):
        raise ValueError("Non-finite GLM params (overflow/underflow in IRLS)")


    # Always synthesize 'const' so downstream code doensn't have to work
    params = result.params.copy()
    if fix_b0:
        # result.params has no 'const' in this mode; add it explicitly.
        params = pd.concat([pd.Series({"const": float(b0_value)}), params])

    return result, X_fit, y_fit, preds, params


def glm_afilt_cov(result, filter_length: int, coef_scale: float = 0.001):
    """Extract the physical ``afilt`` taps and their covariance from a fitted
    inner GLM result (the Gamma-deviance baseline fit).

    Parameters
    ----------
    result : statsmodels.genmod.generalized_linear_model.GLMResultsWrapper
        The fitted inner GLM result returned by ``_fit_glm_given_g`` (or
        ``outer_fit(..., return_coefs=True)`` / ``fit_mrz_ecest(...)``, whose
        5th returned element is this result object). Must contain fitted
        coefficients named ``z0..z{filter_length-1}``.
    filter_length : int
        Number of lagged-tide taps (``filter_setup["filter_length"]``).
    coef_scale : float, default 0.001
        Scale factor applied to the raw GLM coefficients to recover the
        physical filter taps (matches the ``0.001 *`` scaling of the z-column
        predictors in ``_fit_glm_given_g``, i.e. the same convention used for
        ``afilt`` in the model YAML).

    Returns
    -------
    afilt : numpy.ndarray, shape (filter_length,)
        Physical-unit filter taps.
    afilt_cov : numpy.ndarray, shape (filter_length, filter_length)
        Covariance matrix of ``afilt``, suitable for
        ``tidal_filter_frequency_response``.

    Notes
    -----
    ``result.cov_params()`` is the naive (non-robust) GLM/IRLS covariance.
    mrzecest does not currently fit with a GEE/AR1 working covariance the way
    the 2001 report did, and that report found robust (GEE) standard errors
    roughly double the naive ones due to strong residual autocorrelation
    (rho ~ 0.909). So the covariance returned here should be read as an
    optimistic (too-narrow) lower bound on the true uncertainty, not an
    absolute one.
    """
    zcols = [f"z{k}" for k in range(filter_length)]
    params = result.params
    missing = [c for c in zcols if c not in params.index]
    if missing:
        raise ValueError(f"result.params missing expected filter columns: {missing}")

    afilt = coef_scale * params.loc[zcols].to_numpy(dtype=float)
    cov_full = result.cov_params()
    afilt_cov = (coef_scale**2) * cov_full.loc[zcols, zcols].to_numpy(dtype=float)
    return afilt, afilt_cov


def tidal_filter_frequency_response(
    afilt,
    afilt_cov,
    filter_setup: dict,
    freqs_cpd=None,
    ci: float = 0.95,
):
    """Frequency-domain gain/phase of a fitted tidal-displacement filter
    (the ``afilt`` taps), with confidence bands propagated from the
    coefficient covariance matrix.

    This mirrors the point made in Ateljevich (2001) Ch. 11 (and shown in
    Figures 11-5/11-6): the individual lagged-tide filter coefficients
    (``afilt[0]..afilt[n-1]``) are weakly identified on their own -- adjacent
    lags of a band-limited tidal signal are highly collinear -- but the
    transfer function (gain/phase evaluated as a function of frequency) is a
    much better-conditioned linear functional of the same coefficients, and is
    tightly constrained near the frequencies where the tide actually has
    power (around 1 and 2 cycles/day).

    This function is agnostic to which fit produced ``afilt``/``afilt_cov`` --
    use ``glm_afilt_cov(result, filter_length)`` for the baseline Gamma-GLM
    fit, or ``lstsq_afilt_cov(ls_result, model)`` for the least-squares
    touch-up fit, to build the two arguments in physical (already-scaled)
    ``afilt`` units.

    Parameters
    ----------
    afilt : array-like, shape (filter_length,)
        Physical-unit filter taps (i.e. the ``afilt`` array as stored in the
        model YAML), in tap order ``k=0..filter_length-1``.
    afilt_cov : array-like, shape (filter_length, filter_length)
        Covariance matrix of ``afilt``, in the same physical units.
    filter_setup : dict
        Model ``filter_setup`` block (keys ``dt``, ``k0``, ``filter_length``)
        exactly as used by ``build_common_features`` to build the lagged Z
        matrix, so the lag/offset convention here matches the fit.
    freqs_cpd : array-like, optional
        Frequencies (cycles/day) at which to evaluate the transfer function.
        Defaults to 251 points spanning 0-2.5 c/d (matching Ateljevich Fig 11-5).
    ci : float, default 0.95
        Confidence level for the returned bands (e.g. 0.95 -> +/-1.96 sigma).

    Returns
    -------
    pandas.DataFrame
        Indexed by ``freq_cpd``, with columns ``gain_db``, ``gain_db_lo``,
        ``gain_db_hi``, ``phase_deg``, ``phase_deg_lo``, ``phase_deg_hi``.

    Notes
    -----
    See ``glm_afilt_cov``/``lstsq_afilt_cov`` for caveats specific to each
    fit's covariance approximation (both are optimistic relative to the true
    uncertainty, for different reasons: naive IRLS covariance in the GLM case,
    unmodeled residual autocorrelation in both).
    """
    fs = filter_setup
    filter_dt = pd.Timedelta(fs["dt"]).total_seconds()
    k0 = int(fs["k0"])
    filter_len = int(fs["filter_length"])

    a = np.asarray(afilt, dtype=float)
    Sigma = np.asarray(afilt_cov, dtype=float)
    if a.shape != (filter_len,):
        raise ValueError(f"afilt has shape {a.shape}, expected ({filter_len},)")
    if Sigma.shape != (filter_len, filter_len):
        raise ValueError(
            f"afilt_cov has shape {Sigma.shape}, expected ({filter_len}, {filter_len})"
        )

    # Lag (seconds) of each tap relative to the evaluation time t. Matches
    # build_common_features: z_df[f"z{k}"] = elev_tidal.shift(-(k0-k)*dstep),
    # i.e. z_k(t) = elev_tidal(t + (k0 - k) * filter_dt).
    lags = np.array([(k0 - k) * filter_dt for k in range(filter_len)])

    if freqs_cpd is None:
        freqs_cpd = np.linspace(1e-6, 2.5, 251)
    freqs_cpd = np.asarray(freqs_cpd, dtype=float)
    omega = 2.0 * np.pi * freqs_cpd / 86400.0  # cycles/day -> rad/s

    # Basis matrices, shape (n_freq, n_taps).
    phase_mat = np.outer(omega, lags)
    C = np.cos(phase_mat)
    S = np.sin(phase_mat)

    Re = C @ a
    Im = S @ a
    gain = np.hypot(Re, Im)
    phase_rad = np.arctan2(Im, Re)

    # Delta-method propagation of Sigma through H(f) = Re(f) + i*Im(f).
    var_Re = np.einsum("fi,ij,fj->f", C, Sigma, C)
    var_Im = np.einsum("fi,ij,fj->f", S, Sigma, S)
    cov_ReIm = np.einsum("fi,ij,fj->f", C, Sigma, S)

    safe_gain = np.where(gain > 0, gain, np.nan)
    dgain_dRe = Re / safe_gain
    dgain_dIm = Im / safe_gain
    var_gain = (
        dgain_dRe**2 * var_Re
        + dgain_dIm**2 * var_Im
        + 2.0 * dgain_dRe * dgain_dIm * cov_ReIm
    )

    dphase_dRe = -Im / safe_gain**2
    dphase_dIm = Re / safe_gain**2
    var_phase_rad = (
        dphase_dRe**2 * var_Re
        + dphase_dIm**2 * var_Im
        + 2.0 * dphase_dRe * dphase_dIm * cov_ReIm
    )

    # gain_db = 20*log10(gain) -> d(gain_db)/d(gain) = 20/(ln(10)*gain)
    db_per_gain = 20.0 / (np.log(10.0) * safe_gain)
    var_gain_db = db_per_gain**2 * var_gain

    z = norm.ppf(0.5 + ci / 2.0)
    gain_db = 20.0 * np.log10(safe_gain)
    gain_db_se = np.sqrt(var_gain_db)
    phase_deg = np.degrees(phase_rad)
    phase_deg_se = np.degrees(np.sqrt(var_phase_rad))

    out = pd.DataFrame(
        {
            "freq_cpd": freqs_cpd,
            "gain_db": gain_db,
            "gain_db_lo": gain_db - z * gain_db_se,
            "gain_db_hi": gain_db + z * gain_db_se,
            "phase_deg": phase_deg,
            "phase_deg_lo": phase_deg - z * phase_deg_se,
            "phase_deg_hi": phase_deg + z * phase_deg_se,
        }
    ).set_index("freq_cpd")
    return out


def plot_tidal_filter_frequency_response(df, axes=None, label=None):
    """Plot gain (dB) and phase (deg) vs. frequency with shaded confidence
    bands, in the style of Ateljevich (2001) Figures 11-5/11-6.

    Parameters
    ----------
    df : pandas.DataFrame
        Output of ``tidal_filter_frequency_response``.
    axes : (matplotlib.axes.Axes, matplotlib.axes.Axes), optional
        (gain_ax, phase_ax) pair to draw into. A new figure is created if
        omitted.
    label : str, optional
        Legend label (useful when overlaying multiple fits/windows).

    Returns
    -------
    (matplotlib.axes.Axes, matplotlib.axes.Axes)
        The (gain_ax, phase_ax) pair used.
    """
    if axes is None:
        _, axes = plt.subplots(2, 1, sharex=True, figsize=(6, 6))
    ax_gain, ax_phase = axes

    ax_gain.plot(df.index, df["gain_db"], label=label)
    ax_gain.fill_between(df.index, df["gain_db_lo"], df["gain_db_hi"], alpha=0.25)
    ax_gain.set_ylabel("magnitude (dB)")

    ax_phase.plot(df.index, df["phase_deg"], label=label)
    ax_phase.fill_between(df.index, df["phase_deg_lo"], df["phase_deg_hi"], alpha=0.25)
    ax_phase.set_ylabel("phase (degrees)")
    ax_phase.set_xlabel("frequency (c/d)")

    if label is not None:
        ax_gain.legend()

    return ax_gain, ax_phase


def outer_fit(x, data, return_coefs=False, plot_fits=False):
    """
    Fit outer model parameters to optimize energy flux calculations using GLM.
    This function serves as the objective function for an optimization routine that
    calibrates Martinez estimates given outflow and tidal data.
    Parameters
    ----------
    x : array-like
        Optimizer vector containing scaled outer parameter values. Maps to keys
        defined in fit_spec.outer_params with indices corresponding to parameter
        order.
    data : xarray.Dataset
        Input data containing:
        - ndo : observed normalized dissipation
        - d_elev_filt : filtered elevation changes
        - energy : energy values
        - ec_obs : observed energy flux
        - attrs["fit_spec"] : dict with fit configuration including:
            - outer_params : list of dicts with keys "key" and "scale"
            - sb : spring-neap modulation factor
            - so : stratification coefficient (optional in outer_params)
    return_coefs : bool, optional
        If True, return fitted coefficients and predictions alongside objective value.
        Default is False.
    plot_fits : bool, optional
        If True, generate diagnostic plots when call count exceeds thresholds.
        Default is False.
    Returns
    -------
    float or tuple
        If return_coefs is False:
            deviance : float
                GLM deviance (objective to minimize)
        If return_coefs is True:
            tuple of (x, params, ypred, front_spec, result)
            - x : array-like
                Input optimizer vector
            - params : statsmodels parameter series
                Fitted GLM coefficients
            - ypred : DataFrame
                Observed vs fitted energy flux values
            - front_spec : dict
                Frozen stratification-gate geometry (ec_target, gthr, energy_ref, width_frac)
            - result : statsmodels.genmod.generalized_linear_model.GLMResultsWrapper
                The fitted inner GLM result object, needed for
                ``glm_afilt_cov``/``tidal_filter_frequency_response``
                (carries the coefficient covariance, not just point estimates)
    Raises
    ------
    ValueError
        If fit_spec is missing from data.attrs, outer_params is empty,
        required parameters missing from outer_params, or if g_base contains
        non-finite or negative values.

    """
    FAIL = 1.0e99
    use_ols = False
    global calls
    calls = calls + 1
    logger.debug("Entering outer fit with x = %s", x)
    fit_spec = data.attrs.get("fit_spec", None)
    if fit_spec is None:
        raise ValueError(
            "fit_spec missing from data.attrs; cannot interpret outer parameters"
        )

    outer_params = fit_spec.get("outer_params")
    if not outer_params:
        raise ValueError("fit_spec.outer_params is empty")

    # Map optimizer vector -> canonical model parameter values.
    pvals = {}
    for i, p in enumerate(outer_params):
        key = p.get("key")
        if not key:
            raise ValueError(f"outer_params[{i}] is missing a 'key' field")

        scale = float(p.get("scale", 1.0))
        pvals[key] = float(x[i]) * scale

    # Required
    try:
        log10beta = pvals["beta_log10"]
        npow = pvals["npow"]
        area_coef = pvals["area_coef"]
        energy_coef = pvals["energy_coef"]
    except KeyError as e:
        raise ValueError(
            "fit_run.outer_params must include beta_log10, npow, "
            "area_coef, energy_coef; missing {e}"
        )

    # Optional new knobs
    fit_spec = data.attrs["fit_spec"]
    sb = float(fit_spec["sb"])
    so_config = float(fit_spec["so"])

    # If 'so' is present in outer_params, use it; otherwise fall back
    so = float(pvals.get("so", so_config))

    # Inner intercept handling (optional fixed b0)
    fix_b0 = bool(fit_spec.get("fix_b0", False))
    b0_value = float(fit_spec.get("b0_value", 0.0))
    weight_power = float(fit_spec.get("weight_power", 0.0))
    ec_abs_floor = float(fit_spec.get("ec_abs_floor", 0.0))

    # Bounded tidal gate: transport threshold (cfs) and fractional width.
    g_thr_tide = float(pvals["g_thr_tide"])
    width_frac_tide = float(pvals.get("width_frac_tide", fit_spec.get("width_frac_tide", 0.6)))
    width_tide = max(1e-6, width_frac_tide * g_thr_tide)

    ndo = data.ndo
    ec_obs = data.ec_obs
    g0 = 1000.0
    # Base pass: ndomod uses only area correction (energy_coef repurposed elsewhere)
    ndomod_base = ndo_mod(
        data.ndo, data.d_elev_filt, area_coef, data.energy, energy_coef
    ).squeeze()
    g_base = gcalc(ndomod_base, log10beta=log10beta, g0=g0)

    # Check for NaNs or negative values in g_base
    gb = g_base.squeeze().astype(float)
    bad = ~np.isfinite(gb.to_numpy())
    has_negative = (gb < 0).any()

    if bad.any() or has_negative:
        nbad = int(bad.sum())
        first_t = gb.index[np.where(bad)[0][0]] if bad.any() else None
        # cheap context
        logger.debug(
            "ndomod_base min/max: %s %s",
            float(np.nanmin(ndomod_base.values)),
            float(np.nanmax(ndomod_base.values)),
        )
        logger.debug(
            "g_base finite? %s neg? %s first_bad: %s",
            not bad.any(),
            has_negative,
            first_t,
        )
        raise ValueError(
            f"g_base nonfinite or negative: nonfinite={nbad}, negative={has_negative}"
        )

    # First-pass GLM (conditional on g_base) to get beta0/beta1 for EC->g threshold
    try:
        result0, X0, y0, preds0, params0 = _fit_glm_given_g(
            g_base, data, npow=npow, sb=sb, so=so,
            fix_b0=fix_b0, b0_value=b0_value, g_thr_tide=g_thr_tide, width_tide=width_tide,
            weight_power=weight_power, ec_abs_floor=ec_abs_floor, start_params=_warm_start["base"]
        )
    except Exception as e:
        # Infeasible point in outer optimizer: return a huge penalty.
        if return_coefs:
            raise
        logger.exception("GLM failed (base g) at x=%s: %s: %s", x, type(e).__name__, e)
        return FAIL
    _warm_start["base"] = result0.params.to_numpy(dtype=float)
    beta0_0 = float(params0["const"])
    beta1_0 = 0.001 * float(result0.params["gnpow"])

    # Soft g threshold corresponding to EC ~= 1000 (mean; z_sum=0). No upper threshold.
    try:
        gthr = _g_threshold_from_ec(
            20000.0, beta0=beta0_0, beta1=beta1_0, npow=npow, so=so, sb=sb
        )
    except Exception as e:
        # Infeasible point in outer optimizer: return a huge penalty.
        if return_coefs:
            raise
        logger.exception("Invalid g threshold (base pass) at x=%s: %s: %s", x, type(e).__name__, e)
        logger.info("Marking infeasible. Infeasible points are often a local issue that do not compromise the full fit.")
        return FAIL
    w_front = _front_weight(g_base, gthr, width_frac=0.10)

    # Low-energy weight (large at low energy, small at high energy)
    energy_ref = float(np.nanmedian(data.energy.squeeze().astype(float).values))
    if not np.isfinite(energy_ref) or energy_ref <= 0.0:
        raise ValueError(
            "Invalid energy_ref derived from data.energy (must be finite and > 0)."
        )
    low_energy_weight = 1.0 / (1.0 + (data.energy.squeeze().astype(float) / energy_ref))

    # Repurposed energy_coef: amplitude (in ndomod units) of stratification term
    strat_term = energy_coef * w_front * low_energy_weight

    ndomod = (ndomod_base - strat_term).rename("ndo")
    g = gcalc(ndomod, log10beta=log10beta, g0=g0)

    # Final inner fit using the updated g
    try:
        result, X_clean, y_clean, preds, params = _fit_glm_given_g(
            g, data, npow=npow, sb=sb, so=so,
            fix_b0=fix_b0, b0_value=b0_value, g_thr_tide=g_thr_tide, width_tide=width_tide,
            weight_power=weight_power, ec_abs_floor=ec_abs_floor, start_params=_warm_start["final"]
        )
    except Exception as e:
        if return_coefs:
            raise
        logger.exception("GLM failed at x=%s: %s: %s", x, type(e).__name__, e)
        return FAIL
    _warm_start["final"] = result.params.to_numpy(dtype=float)

    logger.debug("NaN check found null: %s", preds.isnull().any(axis=None))
    logger.debug("Condition Number of design matrix: %s", np.linalg.cond(X_clean))
    if (calls > 600000) and plot_fits:
        fig, ax = plt.subplots(1)
        ax.plot(preds.index, preds.values)
        ax.legend(preds.columns)
        plt.show()

    logger.debug("GLM result summary:\n%s", result.summary())  # this has the coefficients that I require

    predictions = result.fittedvalues
    rss = np.sum((y_clean - predictions) ** 2)
    rmse = np.sqrt(rss / len(y_clean))

    ypred = y_clean.copy().to_frame()
    ypred.columns = ["data"]
    ypred["fit"] = np.nan
    ypred.loc[:, "fit"] = predictions

    if ((calls > 1000) | return_coefs) and plot_fits:
        fig, ax = plt.subplots(1)
        ax.plot(ypred.index, ypred.values)
        ax.legend(["data", "fit"])
        plt.show()

    if use_ols:
        out = float(rss)
        logger.debug("RSS %s", out)
    else:
        # GLM objective: deviance (lower is better)
        out = float(result.deviance)
        logger.debug("RMSE %s RSS %s deviance %s", rmse, rss, out)

    # ---- Freeze regime/gating constants for portability (no window stats at eval) ----
    ec_target = 20000.0
    width_frac = 0.10
    # gthr should be computed from final params (no z-term) and ec_target
    # NOTE: the GLM uses a design column scaled by 0.001 (see _fit_glm_given_g).
    # The effective beta1 used in the EC kernel is therefore 0.001 * params['gnpow'].
    try:
        gthr = _g_threshold_from_ec(
            ec_target, float(params["const"]), 0.001 * float(params["gnpow"]), npow, so, sb
        )
    except Exception as e:
        if return_coefs:
            raise
        logger.exception("Invalid g threshold (final pass) at x=%s: %s: %s", x, type(e).__name__, e)
        logger.info("Marking infeasible. Infeasible points are often a local issue that do not compromise the full fit.")
        return FAIL
    # energy_ref must be computed ONCE from the fit window (not recomputed at eval)
    energy_ref = float(np.nanmedian(data["energy"].to_numpy(dtype=float)))
    front_spec = {
        "ec_target": float(ec_target),
        "gthr": float(gthr),
        "energy_ref": float(energy_ref),
        "width_frac": float(width_frac),
    }

    if return_coefs:
        return x, params, ypred, front_spec, result
    else:
        return out


def fit_mrz_ecest(config, elev=None, ndo=None, ec_obs=None, plot_fits=False):
    """Main fitting routine for Martinez EC boundary estimation.

    This function orchestrates the outer optimization loop, which searches over
    beta (log10 scale), npow (shape factor), area_coef, and energy_coef parameters.
    For each candidate outer parameter set, it calls outer_fit() to perform the
    inner GLM fit and compute the objective (deviance).

    Parameters
    ----------
    config : str or dict
        Configuration mapping with keys: filter_setup, so, sb, fit_run, outer_params.
    elev : pandas.Series, optional
        Elevation time series.
    ndo : pandas.Series, optional
        Normalized dissolved oxygen time series.
    ec_obs : pandas.Series, optional
        Observed EC time series.
    plot_fits : bool, default False
        If True, plot intermediate and final fits (when call count exceeds threshold).

    Returns
    -------
    x_res : numpy.ndarray
        Optimal outer parameter vector.
    coefs : pandas.Series
        GLM coefficients (const, gnpow, z0, z1, ...).
    ypred : pandas.DataFrame
        DataFrame with columns ["data", "fit"] showing observed vs predicted EC.
    front_spec : dict
        Frozen stratification-gate geometry (ec_target, gthr, energy_ref, width_frac).
    glm_result : statsmodels.genmod.generalized_linear_model.GLMResultsWrapper
        The fitted inner GLM result at the optimal outer parameters. Pass to
        ``glm_afilt_cov(glm_result, filter_length)`` to get the ``afilt``
        coefficient covariance for ``tidal_filter_frequency_response``.

    Notes
    -----
    The outer optimization via scipy.optimize.minimize will repeatedly call
    outer_fit() with different x values until convergence. outer_fit() then
    fits the inner GLM conditional on the computed g values.
    """
    logger.debug("Entering fit routine")
    t0_glm = time.perf_counter()
    calls_before = calls
    # Fresh fit: don't warm-start the inner GLM from some unrelated previous
    # fit_mrz_ecest() call (e.g. successive calls in a sweep script). Within
    # this call, outer_fit()'s own iterations still warm-start from each other
    # via this same cache (see outer_fit).
    _warm_start["base"] = None
    _warm_start["final"] = None
    _logged_ess["weight_power"] = False
    if isinstance(config, str):
        config = parse_config(config)

    # No legacy/backward constraints: validate and fail fast.
    validate_fit_config(config)

    fit_run = config.get("fit_run")
    if not isinstance(fit_run, dict):
        raise ValueError("fit_run is required and must be a mapping")

    fit_start_key = fit_run.get("start")
    fit_end_key = fit_run.get("end")
    if fit_start_key is None or fit_end_key is None:
        raise ValueError("fit_run must include 'start' and 'end'")
    start = pd.to_datetime(fit_start_key)
    end = pd.to_datetime(fit_end_key)
    solver = str(fit_run.get("solver", "powell")).lower()
    logger.info("GLM fit_mrz_ecest starting: window=%s..%s solver=%s", start, end, solver)

   # Inner fixed-intercept (optional, strict)
    inner = fit_run.get("inner", None)
    fix_b0 = False
    b0_value = 0.0
    weight_power = 0.0
    ec_abs_floor = 0.0
    if inner is not None:
        if not isinstance(inner, dict):
            raise ValueError("fit_run.inner must be a mapping if provided")
        b0spec = inner.get("b0", None)
        if b0spec is not None:
            if not isinstance(b0spec, dict):
                raise ValueError("fit_run.inner.b0 must be a mapping if provided")
            if "fix" not in b0spec or "value" not in b0spec:
                raise ValueError("fit_run.inner.b0 must include keys: fix, value")
            fix_b0 = bool(b0spec["fix"])
            b0_value = float(b0spec["value"])
        weight_power = float(inner.get("weight_power", 0.0))
        ec_abs_floor = float(inner.get("ec_abs_floor", 0.0))

    # Outer parameters: beta_log10, npow, area_coef, energy_coef, so (optional)
    outer_params = fit_run.get("outer_params")
    if not isinstance(outer_params, (list, tuple)) or len(outer_params) == 0:
        raise ValueError(
            "fit_run.outer_params is required and must be a non-empty list"
        )


    # Build x0/bounds from outer_params. Keys must match canonical model param names.
    x0 = []
    bounds = []
    any_finite_bounds = False
    for i, p in enumerate(outer_params):
        if not isinstance(p, dict):
            raise TypeError(f"outer_params[{i}] must be a mapping, got {type(p)}")
        key = p.get("key")
        if not key:
            raise ValueError(f"outer_params[{i}] missing 'key'")
        if "x0" not in p:
            raise ValueError(f"outer_params[{i}] ({key}) missing 'x0'")
        if "bounds" not in p:
            raise ValueError(f"outer_params[{i}] ({key}) missing 'bounds'")
        x0_i = float(p["x0"])
        b = p["bounds"]
        if b is None or (
            isinstance(b, (list, tuple))
            and len(b) == 2
            and b[0] is None
            and b[1] is None
        ):
            bnd = (None, None)
        else:
            if not (isinstance(b, (list, tuple)) and len(b) == 2):
                raise ValueError(
                    f"outer_params[{i}] ({key}) bounds must be [lo, hi] or [null, null]"
                )
            lo = None if b[0] is None else float(b[0])
            hi = None if b[1] is None else float(b[1])
            bnd = (lo, hi)
            if lo is not None or hi is not None:
                any_finite_bounds = True
        # Fail fast if x0 outside finite bounds
        lo, hi = bnd
        if lo is not None and x0_i < lo:
            raise ValueError(f"outer_params[{i}] ({key}) x0 {x0_i} < lower bound {lo}")
        if hi is not None and x0_i > hi:
            raise ValueError(f"outer_params[{i}] ({key}) x0 {x0_i} > upper bound {hi}")
        x0.append(x0_i)
        bounds.append(bnd)

    # ------------------------------------------------------------
    # Common feature construction (single source of truth)
    # ------------------------------------------------------------
    logger.info("GLM fit: building common features (filtering, energy, lagged Z matrix)...")
    t0_features = time.perf_counter()
    ctx = build_common_features(
        ndo=ndo,
        elev=elev,
        filter_setup=config["filter_setup"],
        pad=pd.Timedelta("9d"),
        start=start,
        end=end,
    )
    logger.info(
        "GLM fit: common features built in %.3fs (n_rows=%d)",
        time.perf_counter() - t0_features,
        len(ctx["eval_index"]),
    )

    eval_index = ctx["eval_index"]

    solu_df = pd.concat(
        (
            ec_obs.loc[eval_index],
            ctx["ndo"],  # ndo sliced to eval_index by build_common_features()
            ctx["elev_filt"],
            ctx["elev_tidal"],
            ctx["d_elev_filt"],
            ctx["energy"],
            ctx["Z"],  # DataFrame with z0..z{filter_length-1}
        ),
        axis=1,
    )

    solu_df.columns = [
        "ec_obs",
        "ndo",
        "elev_filt",
        "elev_tidal",
        "d_elev_filt",
        "energy",
    ] + list(ctx["Z"].columns)

    expected_z = int(config["filter_setup"]["filter_length"])
    zcols = [c for c in solu_df.columns if c.lower().startswith("z")]
    if len(zcols) != expected_z:
        raise ValueError(
            f"Expected {expected_z} z columns, got {len(zcols)}: {zcols[:5]}..."
        )

    # Attach fit spec (constants + parameter interpretation) to the data frame.
    solu_df.attrs["fit_spec"] = {
        "so": float(config["so"]),
        "sb": float(config["sb"]),
        "outer_params": outer_params,
        "fix_b0": bool(fix_b0),
        "b0_value": float(b0_value),
        "width_frac_tide": float(config.get("width_frac_tide", 0.6)),
        "weight_power": float(weight_power),
        "ec_abs_floor": float(ec_abs_floor),
    }
    # solu_df.to_csv("test.csv", index=True, header=True, float_format="%.3f")

    tol = float(fit_run.get("tol", 5e-3))
    t0_outer = time.perf_counter()
    logger.info(
        "GLM outer fit starting: solver=%s tol=%.3g x0=%s window=%s..%s",
        solver, tol, [round(v, 4) for v in x0], start, end,
    )
    res = scipy.optimize.minimize(
        outer_fit,
        x0,
        args=(solu_df,),
        tol=tol,
        method=(
            "Nelder-Mead"
            if solver in ("nelder-mead", "nelder_mead", "neldermead")
            else solver
        ),
        bounds=bounds,
    )
    elapsed_outer = time.perf_counter() - t0_outer
    n_outer_calls = calls - calls_before
    logger.info(
        "Optimizer finished: success=%s message=%s nit=%s nfev=%s outer_fit_calls=%d elapsed=%.3fs (%.3fs/call)",
        res.success,
        res.message,
        getattr(res, "nit", None),
        getattr(res, "nfev", None),
        n_outer_calls,
        elapsed_outer,
        elapsed_outer / n_outer_calls if n_outer_calls else float("nan"),
    )

    x_res, coefs, ypred, front_spec, glm_result = outer_fit(
        res.x, solu_df, return_coefs=True, plot_fits=plot_fits
    )

    # Reconstruct canonical parameter values using outer_parasms + scale
    pvals = {}
    for i, p in enumerate(outer_params):
        key = p.get("key")
        if not key:
            raise ValueError(f"outer_params[{i}] missing 'key'")
        scale = float(p.get("scale", 1.0))
        pvals[key] = float(x_res[i]) * scale

    summary_items = [
        ("beta_log10", pvals.get("beta_log10")),
        ("npow", pvals.get("npow")),
        ("g_thr_tide", pvals.get("g_thr_tide")),
        ("area_coef", pvals.get("area_coef")),
        ("energy_coef", pvals.get("energy_coef")),
        ("so", pvals.get("so")),
    ]
    logger.info("%s", " ".join(f"{k}={round(v, 3)}" for k, v in summary_items if v is not None))

    logger.info("beta0 = %s", coefs["const"])
    logger.info("beta1 = 0.001*%s", coefs["gnpow"])
    logger.info(
        "z coefs = 0.001*%s",
        [round(zval, 3) for zval in coefs[coefs.index.str.startswith("z")].values],
    )
    logger.info(
        "GLM fit (fit_mrz_ecest) finished: total elapsed=%.3fs",
        time.perf_counter() - t0_glm,
    )

    return x_res, coefs, ypred, front_spec, glm_result


# Canonical order of the flat parameter vector used by the LS touch-up.
_TOUCHUP_OUTER_KEYS = (
    "beta_log10",
    "npow",
    "g_thr_tide",
    "area_coef",
    "energy_coef",
    "so",
)


def _touchup_bounds(config, model, fix_b0=False):
    """Build (lo, hi) physical-space bounds for the flat touch-up vector.

    Outer parameters inherit bounds from ``fit_run.outer_params`` (expressed in
    physical units by multiplying the scaled bounds by ``scale``). Inner linear
    coefficients (b0, b1, afilt) are unbounded. When ``fix_b0`` is True, b0 is
    held out of the optimized vector entirely.
    """
    cfg = config if isinstance(config, dict) else parse_config(config)
    outer_params = (cfg.get("fit_run") or {}).get("outer_params") or []

    phys_bounds = {}
    for p in outer_params:
        key = p.get("key")
        if not key:
            continue
        scale = float(p.get("scale", 1.0))
        b = p.get("bounds")
        if not (isinstance(b, (list, tuple)) and len(b) == 2):
            phys_bounds[key] = (-np.inf, np.inf)
            continue
        lo = -np.inf if b[0] is None else float(b[0]) * scale
        hi = np.inf if b[1] is None else float(b[1]) * scale
        phys_bounds[key] = (lo, hi)

    lo_vec = []
    hi_vec = []
    for key in _TOUCHUP_OUTER_KEYS:
        lo, hi = phys_bounds.get(key, (-np.inf, np.inf))
        lo_vec.append(lo)
        hi_vec.append(hi)

    # Inner coefficients: (b0,) b1, afilt[k] -> unbounded. b0 omitted if fixed.
    n_inner = (1 if fix_b0 else 2) + len(model["afilt"])
    lo_vec.extend([-np.inf] * n_inner)
    hi_vec.extend([np.inf] * n_inner)

    if _uses_so_x2(model):
        sxb = {**_SO_X2_DEFAULT_BOUNDS, **((cfg.get("fit_run") or {}).get("so_x2_bounds") or {})}
        for key in _SO_X2_KEYS:
            lo, hi = sxb[key]
            lo_vec.append(float(lo))
            hi_vec.append(float(hi))

    return np.asarray(lo_vec, dtype=float), np.asarray(hi_vec, dtype=float)


# Optional trailing touch-up parameters for the X2-dependent ocean end-member
# (Hutton et al. 2016 eq. 6), present only when the model enables it.
_SO_X2_KEYS = ("so_x2_scale_km", "so_x2_exponent")
_SO_X2_DEFAULT_BOUNDS = {"so_x2_scale_km": (5.0, 300.0), "so_x2_exponent": (0.5, 20.0)}


def _uses_so_x2(model):
    return model.get("tide_model", "gate") == "dsg" and float(model.get("so_x2_scale_km", 0.0)) > 0.0


def _pack_touchup(model, fix_b0=False):
    """Pack a canonical model dict into the flat LS vector (physical units).

    When ``fix_b0`` is True, b0 is omitted (held fixed outside the optimizer).
    """
    outer = [float(model[k]) for k in _TOUCHUP_OUTER_KEYS]
    inner = [] if fix_b0 else [float(model["b0"])]
    inner.append(float(model["b1"]))
    inner.extend(float(a) for a in model["afilt"])
    if _uses_so_x2(model):
        inner.extend(float(model[k]) for k in _SO_X2_KEYS)
    return np.asarray(outer + inner, dtype=float)


def _unpack_touchup(vec, model, fix_b0=False, b0_value=0.0):
    """Unpack the flat LS vector back into an updated model dict.

    Only the optimized fields are replaced; frozen structure (filter_setup,
    front, g0, sb) is carried over from ``model``. When ``fix_b0`` is True, b0
    is not read from ``vec`` and is set to ``b0_value``.
    """
    vec = np.asarray(vec, dtype=float)
    n_outer = len(_TOUCHUP_OUTER_KEYS)
    n_afilt = len(model["afilt"])
    out = dict(model)
    for i, key in enumerate(_TOUCHUP_OUTER_KEYS):
        out[key] = float(vec[i])
    if fix_b0:
        out["b0"] = float(b0_value)
        b1_idx = n_outer
    else:
        out["b0"] = float(vec[n_outer])
        b1_idx = n_outer + 1
    out["b1"] = float(vec[b1_idx])
    out["afilt"] = [float(a) for a in vec[b1_idx + 1 : b1_idx + 1 + n_afilt]]
    if _uses_so_x2(model):
        i0 = b1_idx + 1 + n_afilt
        for j, key in enumerate(_SO_X2_KEYS):
            out[key] = float(vec[i0 + j])
    # front/filter_setup/g0/sb are inherited unchanged (frozen).
    out["front"] = dict(model["front"])
    out["filter_setup"] = dict(model["filter_setup"])
    return out


def touchup_error_weights(obs_ec, sb, sigma_abs, rel):
    """Residual weights ``1/sigma`` for the LS touch-up, normalized to median 1.

    ``sigma = sqrt(sigma_abs**2 + (rel*(obs_ec - sb))**2)`` (uS/cm): relative
    error well above ``sb``, absolute error (instrument plus unknown river
    end-member) near it.

    Parameters
    ----------
    obs_ec : array-like
        Observed EC (uS/cm).
    sb : float
        Fresh end-member EC (uS/cm).
    sigma_abs : float
        Absolute EC error (uS/cm), >= 0.
    rel : float
        Relative error on ``obs_ec - sb``, >= 0.

    Returns
    -------
    numpy.ndarray
    """
    if sigma_abs < 0.0 or rel < 0.0 or (sigma_abs == 0.0 and rel == 0.0):
        raise ValueError(f"Need sigma_abs, rel >= 0 and not both 0; got {sigma_abs}, {rel}")
    m = np.asarray(obs_ec, dtype=float) - float(sb)
    sigma = np.sqrt(sigma_abs**2 + (rel * m) ** 2)
    w = 1.0 / sigma
    return w / np.median(w)


def _build_touchup_problem(config, model, elev=None, ndo=None, ec_obs=None):
    """Build the residual/Jacobian closures, start vector, and bounds shared
    by ``touchup_least_squares`` (which optimizes them) and
    ``touchup_jacobian_at`` (which evaluates them once, at a fixed point, with
    no optimization). Pulling this out means the two never drift apart.

    Returns
    -------
    dict with keys ``residual``, ``jac`` (callables of the flat vector),
    ``x0`` (``model`` packed into that vector, clipped to bounds), ``lo``,
    ``hi`` (bound arrays), ``fix_b0``, ``b0_value``, ``touchup_weight`` (the
    per-observation weight array actually applied to the residual, all-ones
    if unweighted), ``touchup_weight_power`` (the config value used to build
    it -- see ``fit_run.touchup_weight_power``).
    """
    cfg = config if isinstance(config, dict) else parse_config(config)
    validate_fit_config(cfg)

    fit_run = cfg.get("fit_run") or {}
    start = pd.to_datetime(fit_run["start"])
    end = pd.to_datetime(fit_run["end"])

    # Honor the baseline inner intercept convention: if b0 is fixed in the
    # fitting config, hold it out of the LS vector too (apples-to-apples with
    # the GLM fit rather than silently adding a degree of freedom).
    inner_spec = fit_run.get("inner") or {}
    b0spec = inner_spec.get("b0") or {}
    fix_b0 = bool(b0spec.get("fix", False))
    b0_value = float(b0spec.get("value", 0.0))

    sb = float(model["sb"])
    g0 = float(model.get("g0", 5000.0))
    width_frac_tide = float(model.get("width_frac_tide", 0.6))
    tide_model = model.get("tide_model", "gate")
    if tide_model == "dsg":
        x_station_km = float(model["x_station_km"])
        profile_exponent = float(model["profile_exponent"])
    gthr = float(model["front"]["gthr"])
    energy_ref = float(model["front"]["energy_ref"])
    width_frac = float(model["front"]["width_frac"])

    # Build all shared features exactly once on the fit window.
    logger.info("LS touch-up: building common features (filtering, energy, lagged Z matrix)...")
    t0_features = time.perf_counter()
    ctx = build_common_features(
        ndo=ndo,
        elev=elev,
        filter_setup=cfg["filter_setup"],
        pad=pd.Timedelta("9d"),
        start=start,
        end=end,
    )
    logger.info(
        "LS touch-up: common features built in %.3fs (n_rows=%d)",
        time.perf_counter() - t0_features,
        len(ctx["eval_index"]),
    )
    eval_index = ctx["eval_index"]
    ndo_eval = ctx["ndo"]
    d_elev_filt = ctx["d_elev_filt"]
    energy = ctx["energy"].squeeze().astype(float)
    Z = ctx["Z"].to_numpy(dtype=float)

    obs = ec_obs.loc[eval_index].squeeze().astype(float).to_numpy()

    # Static residual mask: finite observations, excluding row 0 (ec_kernel
    # sets EC[0]=NaN by construction). Fixed across iterations so the residual
    # vector length is constant.
    mask = np.isfinite(obs)
    mask[0] = False
    if not mask.any():
        raise ValueError("No finite observations on the fit window for LS touch-up.")
    obs_masked = obs[mask]

    # Optional high-EC weighting for the touch-up's own (absolute-EC-unit) SSE
    # objective: weight_i = (obs_ec_i / median(obs_ec))**touchup_weight_power.
    # Distinct from -- and NOT the same knob as -- fit_run.inner.weight_power
    # (the inner Gamma GLM's var_weights, tried at 1.0 and reverted: it
    # destabilized the outer fit and collapsed energy_coef; see README). The
    # touch-up already uses absolute (not relative/deviance) squared error, so
    # it doesn't share the GLM's exact failure mode, but the same instability
    # risk (an outer parameter absorbing the extra high-EC pressure) applies --
    # watch beta_log10/area_coef/energy_coef when experimenting with this.
    # Normalizing by the median (rather than raw EC) keeps weight_power=1
    # interpretable (points at 2x the typical EC get ~2x the weight) and keeps
    # weight magnitudes near 1 regardless of npow/weight_power=0 unweighted.
    touchup_weight_power = float(fit_run.get("touchup_weight_power", 0.0))
    touchup_error_model = fit_run.get("touchup_error_model")
    if touchup_error_model is not None:
        if touchup_weight_power != 0.0:
            raise ValueError("fit_run.touchup_error_model and touchup_weight_power are mutually exclusive.")
        touchup_weight = touchup_error_weights(
            obs_masked, sb, float(touchup_error_model["abs"]), float(touchup_error_model["rel"])
        )
        ess = effective_sample_size(touchup_weight**2)
        n = touchup_weight.size
        logger.info(
            "LS touch-up touchup_error_model abs=%.3g rel=%.3g: effective sample size %.1f / %d (%.1f%%)",
            float(touchup_error_model["abs"]), float(touchup_error_model["rel"]), ess, n, 100.0 * ess / n,
        )
    elif touchup_weight_power != 0.0:
        obs_median = float(np.median(obs_masked))
        if not (obs_median > 0):
            raise ValueError("Cannot apply touchup_weight_power: median(obs_masked) <= 0.")
        touchup_weight = np.power(obs_masked / obs_median, touchup_weight_power)
        ess = effective_sample_size(touchup_weight**2)
        n = touchup_weight.size
        logger.info(
            "LS touch-up touchup_weight_power=%.3g: effective sample size %.1f / %d (%.1f%%)",
            touchup_weight_power, ess, n, 100.0 * ess / n,
        )
    else:
        touchup_weight = np.ones_like(obs_masked)

    low_energy_weight = 1.0 / (1.0 + (energy / energy_ref))
    lew = low_energy_weight.to_numpy(dtype=float)

    n_afilt = len(model["afilt"])
    n_outer = len(_TOUCHUP_OUTER_KEYS)
    use_so_x2 = _uses_so_x2(model)
    PENALTY = 1.0e6

    # Of the ~20 parameters in the flat vector, only these 3 (by position in
    # _TOUCHUP_OUTER_KEYS: beta_log10, area_coef, energy_coef) actually feed
    # the g-model integrator (via ndomod_base/gcalc, twice per full forward
    # pass). The rest -- npow, g_thr_tide, so, and all inner linear params
    # (b0, b1, afilt) -- only affect ec_kernel *given* g. A naive finite-diff
    # Jacobian re-integrates g for every one of the ~20 columns; caching g
    # across the ~17 columns that don't touch it cuts that down to ~4
    # integrations per Jacobian (see README "LS touch-up performance").
    G_PARAM_IDX = (0, 3, 4)  # beta_log10, area_coef, energy_coef

    def compute_g(beta_log10, area_coef, energy_coef):
        """Run the (two-pass, stratification-corrected) g-model integration.
        This is the expensive part of a forward pass -- isolated here so its
        result can be cached/reused across Jacobian columns that don't touch
        beta_log10/area_coef/energy_coef.
        """
        ndomod_base = ndo_mod(ndo_eval, d_elev_filt, area_coef, energy, energy_coef).squeeze()
        g_base = gcalc(ndomod_base, log10beta=beta_log10, g0=g0)
        w_front = _front_weight(g_base, gthr, width_frac=width_frac)
        strat_term = energy_coef * w_front.to_numpy(dtype=float) * lew
        ndomod = (ndomod_base.to_numpy(dtype=float) - strat_term)
        ndomod = pd.Series(ndomod, index=eval_index, name="ndo")
        g = gcalc(ndomod, log10beta=beta_log10, g0=g0)
        return g.to_numpy(dtype=float)

    def residual_given_g(g_arr, vec):
        """Cheap, g-independent tail of the forward pass: kernel-only params."""
        (_beta_log10, npow, g_thr_tide, _area_coef, _energy_coef, so) = vec[:n_outer]
        width_tide = max(1e-6, width_frac_tide * g_thr_tide)
        if fix_b0:
            b0 = b0_value
            b1 = vec[n_outer]
            i_af = n_outer + 1
        else:
            b0 = vec[n_outer]
            b1 = vec[n_outer + 1]
            i_af = n_outer + 2
        afilt = vec[i_af : i_af + n_afilt]
        so_x2_scale, so_x2_exp = vec[i_af + n_afilt : i_af + n_afilt + 2] if use_so_x2 else (0.0, 0.0)

        z_sum = Z @ np.asarray(afilt, dtype=float)
        if tide_model == "dsg":
            ec = ec_kernel_dsg(g_arr, z_sum, b0, b1, npow, so, sb, x_station_km, profile_exponent,
                               float(so_x2_scale), float(so_x2_exp))
        else:
            ec = ec_kernel(g_arr, z_sum, b0, b1, npow, so, sb, g_thr_tide, width_tide)

        res = ec[mask] - obs_masked
        # Guard: replace any nonfinite residual (e.g. transient negative g under
        # fractional power) with a large finite penalty so TRF steers away.
        bad = ~np.isfinite(res)
        if bad.any():
            res = res.copy()
            res[bad] = PENALTY
        return res * touchup_weight

    # Single-slot cache keyed on the exact (beta_log10, area_coef, energy_coef)
    # triple: TRF and finite-differencing both re-evaluate the SAME base point
    # repeatedly (once per Jacobian column) before moving to the next iterate.
    _g_cache = {"key": None, "g": None}

    def g_for(vec):
        key = (float(vec[0]), float(vec[3]), float(vec[4]))
        if _g_cache["key"] != key:
            _g_cache["g"] = compute_g(*key)
            _g_cache["key"] = key
        return _g_cache["g"]

    def residual(vec):
        return residual_given_g(g_for(vec), vec)

    lo, hi = _touchup_bounds(cfg, model, fix_b0=fix_b0)

    # Parameters held fixed: pinned via equal config bounds (e.g. area_coef),
    # and g_thr_tide under the dsg tide model (it does not enter the kernel).
    free = lo < hi
    if tide_model == "dsg":
        free[_TOUCHUP_OUTER_KEYS.index("g_thr_tide")] = False

    def jac_cols(vec, cols):
        """Forward-difference Jacobian columns ``cols`` that reuses the cached
        g(t) trajectory for every column except the 3 in G_PARAM_IDX -- avoids
        re-running the g-model integrator for the other ~17 (mostly linear,
        kernel-only) parameters. Step size and bound-awareness mirror scipy's
        own default 2-point finite-difference scheme, so results match the
        previous (uncached) finite-diff Jacobian to numerical precision.
        """
        f0 = residual(vec)  # also (re)warms the cache at this x
        base_g = g_for(vec)  # guaranteed cache hit after the line above
        eps_sqrt = np.sqrt(np.finfo(float).eps)
        J = np.empty((f0.size, len(cols)))
        for c, j in enumerate(cols):
            h = eps_sqrt * max(abs(vec[j]), 1.0)
            if vec[j] + h > hi[j]:  # TRF can call jac right at the upper bound
                h = -h
            vec_p = vec.copy()
            vec_p[j] += h
            if j in G_PARAM_IDX:
                f1 = residual(vec_p)  # touches g -> full re-integration
            else:
                f1 = residual_given_g(base_g, vec_p)  # reuse cached g
            J[:, c] = (f1 - f0) / h
        return J

    def jac(vec):
        return jac_cols(vec, range(vec.size))

    x0 = _pack_touchup(model, fix_b0=fix_b0)
    # Keep the start point inside the bounds for TRF.
    x0 = np.clip(x0, lo, hi)

    return {
        "residual": residual,
        "jac": jac,
        "jac_cols": jac_cols,
        "free": free,
        "x0": x0,
        "lo": lo,
        "hi": hi,
        "fix_b0": fix_b0,
        "b0_value": b0_value,
        "touchup_weight": touchup_weight,
        "touchup_weight_power": touchup_weight_power,
        "touchup_error_model": touchup_error_model,
    }


def touchup_least_squares(config, model, elev=None, ndo=None, ec_obs=None):
    """Least-squares 'touch-up' of a fitted model, seeded at the GLM solution.

    This performs a *local* Levenberg-Marquardt/TRF minimization of the plain
    sum-of-squared residuals ``(EC_pred - EC_obs)`` in EC units, over all model
    parameters simultaneously (the six outer/nonlinear parameters plus the inner
    linear kernel coefficients b0, b1, and the lagged tidal coefficients afilt).

    The stratification gating geometry from the baseline fit
    (``model['front']`` : gthr, energy_ref, width_frac) is **frozen**, so the
    touch-up is a well-defined local refinement around the original outcome
    (up to bounds-hugging). Features are built once and reused every iteration.

    Optional high-EC weighting: ``config['fit_run']['touchup_weight_power']``
    (default 0.0 = unweighted, original behavior) raises each residual's
    weight to ``(obs_ec / median(obs_ec)) ** touchup_weight_power`` before
    squaring, so the TRF objective becomes ``sum(w_i**2 * (EC_pred-EC_obs)_i**2)``
    -- the same convention as PEST's ``Phi = sum(w_i**2 * r_i**2)``. This is a
    *different* knob from ``fit_run.inner.weight_power`` (the baseline GLM's
    ``var_weights``, which was tried and reverted -- see README); the touch-up
    already works in absolute EC units, not relative deviance. No other code
    needs to change: ``jac`` finite-differences ``residual`` directly, so the
    weighting propagates automatically into the Jacobian and every downstream
    covariance/superparameter diagnostic that consumes the resulting
    ``ls_result``.

    Alternative error-model weighting: ``config['fit_run']['touchup_error_model']``
    = ``{abs: sigma_abs, rel: r}`` (uS/cm, fraction) weights each residual by
    ``1/sigma_i`` with ``sigma_i = sqrt(sigma_abs**2 + (r*(obs_i - sb))**2)``
    (see :func:`touchup_error_weights`), i.e. relative error above the floor
    and absolute error near ``sb``. Mutually exclusive with
    ``touchup_weight_power``.

    Parameters
    ----------
    config : str or dict
        Fitting configuration (used only for the outer-parameter bounds).
    model : dict
        Canonical model dict from the baseline fit (e.g. build_model_from_fit()).
        Serves as the optimizer start point x0.
    elev, ndo, ec_obs : pandas.Series
        Elevation, Net Delta Outflow, and observed EC. The fit window is taken
        from ``config['fit_run']`` start/end.

    Returns
    -------
    model_ls : dict
        Refined canonical model dict (validated).
    result : scipy.optimize.OptimizeResult
        The least_squares result object.
    """
    logger.info("LS touch-up starting: building problem (features, weights, x0/bounds)")
    t0_setup = time.perf_counter()
    problem = _build_touchup_problem(config, model, elev=elev, ndo=ndo, ec_obs=ec_obs)
    logger.info(
        "LS touch-up problem built in %.3fs; starting TRF optimization (n_params=%d)",
        time.perf_counter() - t0_setup,
        len(problem["x0"]),
    )

    t0_ls = time.perf_counter()
    free = problem["free"]
    free_idx = np.flatnonzero(free)
    x_full0 = problem["x0"]

    def embed(v):
        x = x_full0.copy()
        x[free] = v
        return x

    result = scipy.optimize.least_squares(
        lambda v: problem["residual"](embed(v)),
        x_full0[free],
        jac=lambda v: problem["jac_cols"](embed(v), free_idx),
        bounds=(problem["lo"][free], problem["hi"][free]),
        method="trf",
        x_scale="jac",
    )
    # Report in the full parameter layout; held-fixed columns of jac are zero.
    result.x = embed(result.x)
    jac_full = np.zeros((result.jac.shape[0], free.size))
    jac_full[:, free] = result.jac
    result.jac = jac_full
    result.free = free
    elapsed_ls = time.perf_counter() - t0_ls
    logger.info(
        "LS touch-up finished: success=%s status=%s cost=%.6g nfev=%s njev=%s elapsed=%.3fs (%.3fs/eval)",
        result.success,
        result.status,
        float(result.cost),
        getattr(result, "nfev", None),
        getattr(result, "njev", None),
        elapsed_ls,
        elapsed_ls / result.nfev if getattr(result, "nfev", 0) else float("nan"),
    )

    model_ls = _unpack_touchup(
        result.x, model, fix_b0=problem["fix_b0"], b0_value=problem["b0_value"]
    )
    validate_model(model_ls)
    return model_ls, result


def touchup_jacobian_at(config, model, elev=None, ndo=None, ec_obs=None):
    """Evaluate the touch-up residual and Jacobian **once**, at ``model``'s
    own (already-fitted) parameter values -- no optimization at all.

    Use this to recover a ``touchup_least_squares``-compatible result object
    (for ``touchup_param_correlation``, ``touchup_superparameters``,
    ``lstsq_afilt_cov``, ``touchup_conditioning_check``, ...) for a model that
    was already fitted and saved to YAML (e.g. ``model_ls_2024.yaml``), without
    re-running the TRF optimization. Cost is one Jacobian evaluation (~2x
    n_params forward-model passes, further reduced by the g(t) cache for the
    ~17 columns that don't touch beta_log10/area_coef/energy_coef) -- the
    minimum possible, versus the many Jacobian evaluations a full re-fit does.

    Parameters
    ----------
    config : str or dict
        Fitting configuration (must match what produced ``model``, at least
        for ``fit_run.start/end/inner.b0`` and ``filter_setup``).
    model : dict
        The already-fitted canonical model dict (e.g. loaded from
        ``model_ls_2024.yaml`` via ``read_model_yaml``) to evaluate at.
    elev, ndo, ec_obs : pandas.Series
        Same inputs ``touchup_least_squares`` would need.

    Returns
    -------
    types.SimpleNamespace
        With ``.x`` (the packed parameter vector for ``model``), ``.fun``
        (residuals at that point), ``.jac`` (Jacobian at that point), and
        ``.cost`` (``0.5 * sum(fun**2)``) -- the subset of
        ``scipy.optimize.OptimizeResult``'s API the diagnostics rely on.
    """
    problem = _build_touchup_problem(config, model, elev=elev, ndo=ndo, ec_obs=ec_obs)
    x0 = problem["x0"]
    fun = problem["residual"](x0)
    jac = problem["jac"](x0)
    cost = 0.5 * float(np.dot(fun, fun))
    return SimpleNamespace(x=x0, fun=fun, jac=jac, cost=cost, success=True, status=0)


def lstsq_afilt_cov(ls_result, model, fix_b0: bool = False):
    """Extract the physical ``afilt`` taps and their (Gauss-Newton) covariance
    from a ``touchup_least_squares`` result.

    The LS touch-up is a joint nonlinear fit over the ~20 outer+inner
    parameters at once (see ``_TOUCHUP_OUTER_KEYS``, ``_pack_touchup``), so
    there is no GLM-style ``cov_params()`` available. Instead we use the
    standard asymptotic covariance approximation for nonlinear least squares:
    ``cov = s^2 * (J^T J)^-1``, where ``J`` is the Jacobian at the solution
    (``ls_result.jac``) and ``s^2 = RSS / (n_obs - n_params)`` is the residual
    variance. ``numpy.linalg.pinv`` is used instead of a direct inverse
    because the Jacobian can be near-singular for exactly the reason this
    diagnostic exists (collinear lagged-tide columns).

    Parameters
    ----------
    ls_result : scipy.optimize.OptimizeResult
        The second return value of ``touchup_least_squares``.
    model : dict
        The canonical model dict passed to ``touchup_least_squares`` as the
        LS start point (only used here to recover ``len(model["afilt"])`` and
        the flat-vector layout via ``_TOUCHUP_OUTER_KEYS``).
    fix_b0 : bool, default False
        Must match the ``fix_b0`` value used for the ``touchup_least_squares``
        call that produced ``ls_result`` (i.e. ``fit_run.inner.b0.fix`` in the
        fitting config), so the afilt block is sliced out of the flat vector
        at the right offset.

    Returns
    -------
    afilt : numpy.ndarray, shape (n_afilt,)
        Physical-unit filter taps at the LS solution.
    afilt_cov : numpy.ndarray, shape (n_afilt, n_afilt)
        Approximate covariance of ``afilt``, suitable for
        ``tidal_filter_frequency_response``.

    Notes
    -----
    This is a *local*, asymptotic approximation valid near the optimum found
    by TRF -- it says nothing about the (frozen) stratification gate geometry
    or about the correlated-residual issue that also affects the GLM fit's
    covariance (see ``glm_afilt_cov``). Treat it as another optimistic lower
    bound on the true uncertainty, not an absolute one.
    """
    n_afilt = len(model["afilt"])
    n_outer = len(_TOUCHUP_OUTER_KEYS)
    b1_idx = n_outer if fix_b0 else n_outer + 1
    afilt_slice = slice(b1_idx + 1, b1_idx + 1 + n_afilt)

    x = np.asarray(ls_result.x, dtype=float)
    afilt = x[afilt_slice]

    cov_full = _ls_touchup_cov_full(ls_result)
    afilt_cov = cov_full[afilt_slice, afilt_slice]
    return afilt, afilt_cov


def _ls_touchup_cov_full(ls_result):
    """Gauss-Newton covariance approximation for a full ``touchup_least_squares``
    solution: ``cov = s^2 * pinv(J^T J)``, where ``J = ls_result.jac`` is the
    Jacobian at the solution and ``s^2 = RSS / (n_obs - n_params)``.

    ``pinv`` (rather than a direct inverse) is used because ``J`` can be
    near-singular -- e.g. exactly when two parameters are collinear, which is
    the situation this diagnostic exists to expose. Shared by
    ``lstsq_afilt_cov`` (afilt-only block) and ``touchup_param_correlation``
    (full parameter set).

    The touch-up parameter vector spans a huge range of raw physical units
    (e.g. ``area_coef`` ~1e9 vs. ``npow`` ~0.6), so ``J.T @ J`` built from the
    *raw* Jacobian can span ~20 orders of magnitude and swamp float64
    precision, causing ``pinv``'s rank-cutoff to spuriously zero out
    perfectly well-determined directions. To avoid that, Jacobian columns
    are first equilibrated to unit L2 norm (standard Jacobi preconditioning
    of the normal equations) before the pseudo-inverse, and the result is
    transformed back to physical units afterward. This is a pure numerical
    fix, not a modeling choice: Pearson correlations computed from the
    returned covariance are mathematically invariant to any such per-column
    rescaling, so this only changes the *numerical reliability* of the
    result, not what it means.
    """
    J = np.asarray(ls_result.jac, dtype=float)
    resid = np.asarray(ls_result.fun, dtype=float)
    n_resid, n_params = J.shape
    dof = max(n_resid - n_params, 1)
    s2 = float(np.sum(resid**2)) / dof

    col_norm = np.linalg.norm(J, axis=0)
    safe_norm = np.where(col_norm > 0, col_norm, 1.0)
    J_eq = J / safe_norm
    cov_eq = s2 * np.linalg.pinv(J_eq.T @ J_eq, hermitian=True)
    return cov_eq / np.outer(safe_norm, safe_norm)


def _ls_touchup_cov_full_raw(ls_result):
    """Pre-fix Gauss-Newton covariance: ``s^2 * pinv(J^T J)`` on the *raw*,
    unequilibrated Jacobian, with no column preconditioning.

    Kept only as an explicit A/B baseline for ``_ls_touchup_cov_full`` (the
    column-equilibrated version actually used everywhere else) -- e.g. via
    ``touchup_conditioning_check`` -- so the effect of the equilibration fix
    can be inspected in a single run, from the same ``ls_result``, with no
    need to re-fit anything. Do not use this for real diagnostics; prefer
    ``_ls_touchup_cov_full``.
    """
    J = np.asarray(ls_result.jac, dtype=float)
    resid = np.asarray(ls_result.fun, dtype=float)
    n_resid, n_params = J.shape
    dof = max(n_resid - n_params, 1)
    s2 = float(np.sum(resid**2)) / dof
    return s2 * np.linalg.pinv(J.T @ J)


def _cov_to_corr(cov):
    """Normalize a covariance matrix into a Pearson correlation matrix
    (``corr_ij = cov_ij / sqrt(cov_ii * cov_jj)``), suppressing div/invalid
    warnings for exactly-zero-variance rows/columns.
    """
    sd = np.sqrt(np.diag(cov))
    with np.errstate(invalid="ignore", divide="ignore"):
        return cov / np.outer(sd, sd)


def touchup_conditioning_check(ls_result, model, fix_b0: bool = False):
    """Compare the pre-fix (raw) and post-fix (column-equilibrated) parameter
    correlation matrices computed from the *same* ``ls_result.jac`` -- no
    re-fit required, since both are just different linear-algebra
    post-processing of the one Jacobian already in hand.

    Use this to directly verify whether the equilibration fix in
    ``_ls_touchup_cov_full`` actually changes anything for a given fit (it
    should leave things essentially unchanged if the raw computation
    happened not to be numerically fragile for that particular Jacobian, or
    show real differences if it was).

    Parameters
    ----------
    ls_result : scipy.optimize.OptimizeResult
        Result of ``touchup_least_squares``.
    model : dict
        Model dict passed to ``touchup_least_squares`` (used only for
        parameter names/labeling).
    fix_b0 : bool, default False
        Must match the ``fix_b0`` used to produce ``ls_result``.

    Returns
    -------
    pandas.DataFrame
        Long-format table with columns ``param_a``, ``param_b``,
        ``corr_raw``, ``corr_eq``, ``abs_diff``, one row per off-diagonal
        parameter pair, sorted by ``abs_diff`` descending (largest
        discrepancies -- i.e. the pairs most affected by the conditioning
        fix -- first).
    """
    names = _touchup_param_names(model, fix_b0=fix_b0)
    corr_raw = _cov_to_corr(_ls_touchup_cov_full_raw(ls_result))
    corr_eq = _cov_to_corr(_ls_touchup_cov_full(ls_result))

    n = len(names)
    rows = []
    for i in range(n):
        for j in range(i + 1, n):
            rows.append(
                (
                    names[i],
                    names[j],
                    float(corr_raw[i, j]),
                    float(corr_eq[i, j]),
                    float(abs(corr_eq[i, j] - corr_raw[i, j])),
                )
            )
    df = pd.DataFrame(rows, columns=["param_a", "param_b", "corr_raw", "corr_eq", "abs_diff"])
    return df.sort_values("abs_diff", ascending=False, ignore_index=True)


def touchup_param_correlation(ls_result, model, fix_b0: bool = False):
    """Full parameter correlation matrix for a ``touchup_least_squares`` fit.

    Generalizes ``lstsq_afilt_cov`` from the ``afilt`` block to *all*
    parameters in the flat touch-up vector (the 6 outer/nonlinear params,
    ``b0``/``b1``, and every ``afilt`` tap), and normalizes the Gauss-Newton
    covariance into a correlation matrix.

    This mirrors the PEST parameter-correlation diagnostic in Sandhu & Zhou
    (2015, DWR 36th Annual Progress Report Ch. 7, Table 7-2), which is how
    that study caught a perfectly collinear (``corr = -1``) pair (``S_o`` and
    the intercept ``beta_0``) and dropped the redundant one. Use this to spot
    any analogous near-\u00b11 pairs in the current parameterization -- e.g. if
    ``so``/``b0`` or ``npow``/``beta_log10`` turn out to be non-identifiable
    together -- before trusting individual parameter values or bounds.

    Parameters
    ----------
    ls_result : scipy.optimize.OptimizeResult
        Result of ``touchup_least_squares``.
    model : dict
        Model dict passed to ``touchup_least_squares`` (used only to recover
        ``len(model["afilt"])`` for labeling).
    fix_b0 : bool, default False
        Must match the ``fix_b0`` used to produce ``ls_result``.

    Returns
    -------
    pandas.DataFrame
        Square correlation matrix, indexed and labeled by parameter name:
        ``_TOUCHUP_OUTER_KEYS``, then ``b0`` (if free), ``b1``, then
        ``afilt0..afilt{N-1}``.

    Notes
    -----
    Same caveats as ``lstsq_afilt_cov``: this is a local, asymptotic estimate
    at the optimum found by TRF, optimistic relative to the true uncertainty
    (unmodeled residual autocorrelation, frozen front-spec geometry).
    """
    names = _touchup_param_names(model, fix_b0=fix_b0)
    corr = _cov_to_corr(_ls_touchup_cov_full(ls_result))
    return pd.DataFrame(corr, index=names, columns=names)


def _touchup_param_names(model, fix_b0: bool = False):
    """Parameter names for the flat touch-up vector, in ``_pack_touchup``
    order: ``_TOUCHUP_OUTER_KEYS``, then ``b0`` (if free), ``b1``, then
    ``afilt0..afilt{N-1}``. Shared by ``touchup_param_correlation`` and
    ``touchup_superparameters``.
    """
    n_afilt = len(model["afilt"])
    names = list(_TOUCHUP_OUTER_KEYS)
    if not fix_b0:
        names.append("b0")
    names.append("b1")
    names.extend(f"afilt{k}" for k in range(n_afilt))
    if _uses_so_x2(model):
        names.extend(_SO_X2_KEYS)
    return names


def afilt_frequency_target_vectors(model, filter_setup: dict, freqs_cpd, fix_b0: bool = False):
    """Build target combination vectors for ``rotate_superparameters_toward``
    that treat the ``afiltN`` taps *as a unit*, via their (real, imaginary)
    frequency response at chosen tidal frequencies, instead of as individual
    lags.

    ``Re(f) = sum_k afilt_k * cos(omega_f * lag_k)`` and
    ``Im(f) = sum_k afilt_k * sin(omega_f * lag_k)`` are the same linear
    functionals of ``afilt`` used by ``tidal_filter_frequency_response`` to
    get gain/phase -- reusing that exact lag convention here means the
    returned directions correspond 1:1 to "the gain/phase at frequency f",
    just expressed in the full touch-up parameter space (zeros outside the
    afilt block) so they can be handed straight to
    ``rotate_superparameters_toward``.

    Parameters
    ----------
    model : dict
        Canonical model dict (only ``len(model["afilt"])`` is used).
    filter_setup : dict
        Model ``filter_setup`` block (keys ``dt``, ``k0``, ``filter_length``),
        exactly as passed to ``tidal_filter_frequency_response``.
    freqs_cpd : float or array-like
        Frequency (or frequencies), in cycles/day, e.g. ``1.0`` (diurnal) or
        ``1.9324`` (M2 semidiurnal).
    fix_b0 : bool, default False
        Must match the ``fix_b0`` used for ``touchup_superparameters``.

    Returns
    -------
    pandas.DataFrame
        Indexed like ``_touchup_param_names(model, fix_b0=fix_b0)``, with two
        columns per frequency (``Re_<f>cpd``, ``Im_<f>cpd``). Pass directly as
        ``target=`` to ``rotate_superparameters_toward`` -- e.g. all
        frequency/quadrature columns together define "the tidal response as a
        whole" as a single (2 * n_freqs)-dimensional subspace, rather than
        rotating toward any one tap.
    """
    n_afilt = len(model["afilt"])
    names = _touchup_param_names(model, fix_b0=fix_b0)
    afilt_pos = [names.index(f"afilt{k}") for k in range(n_afilt)]

    fs = filter_setup
    filter_dt = pd.Timedelta(fs["dt"]).total_seconds()
    k0 = int(fs["k0"])
    lags = np.array([(k0 - k) * filter_dt for k in range(n_afilt)])

    freqs_cpd = np.atleast_1d(np.asarray(freqs_cpd, dtype=float))
    omega = 2.0 * np.pi * freqs_cpd / 86400.0
    phase_mat = np.outer(omega, lags)  # (n_freq, n_afilt)
    C = np.cos(phase_mat)
    S = np.sin(phase_mat)

    cols = {}
    for i, f in enumerate(freqs_cpd):
        re = np.zeros(len(names))
        im = np.zeros(len(names))
        re[afilt_pos] = C[i]
        im[afilt_pos] = S[i]
        cols[f"Re_{f:g}cpd"] = re
        cols[f"Im_{f:g}cpd"] = im
    return pd.DataFrame(cols, index=names)


def top_correlated_param_pairs(corr_df, threshold: float = 0.9):
    """Off-diagonal parameter pairs from ``touchup_param_correlation`` whose
    |correlation| exceeds ``threshold``, sorted by |correlation| descending.

    Returns
    -------
    pandas.DataFrame
        Columns ``param_a``, ``param_b``, ``corr``.
    """
    arr = corr_df.to_numpy()
    names = corr_df.index.to_numpy()
    rows = []
    n = len(names)
    for i in range(n):
        for j in range(i + 1, n):
            c = arr[i, j]
            if np.isfinite(c) and abs(c) >= threshold:
                rows.append((names[i], names[j], float(c)))
    rows.sort(key=lambda r: abs(r[2]), reverse=True)
    return pd.DataFrame(rows, columns=["param_a", "param_b", "corr"])


def touchup_superparameters(ls_result, model, fix_b0: bool = False, scale=None):
    """PEST-style SVD decomposition of the touch-up Jacobian into orthogonal
    parameter combinations ("superparameters"), ranked by how well the data
    constrain them.

    This generalizes ``touchup_param_correlation`` (which only flags *pairs*)
    to arbitrary linear combinations: it diagonalizes the (scaled) Jacobian
    directly instead of the correlation matrix, so a multi-way ridge (e.g.
    3-4 parameters that trade off jointly, not just two) shows up as a single
    near-zero singular value with a loading vector spread across all of them.
    This is the same idea as PEST's SVD-assist / superparameters (Tonkin &
    Doherty, 2005) and the composite-sensitivity analysis in Sandhu & Zhou
    (2015) Ch. 7, applied directly to ``mrzecest``'s touch-up parameter set.

    Columns of the Jacobian are scaled by each parameter's own fitted
    magnitude (``|x_i|``, floored to avoid dividing by ~0 for parameters like
    a fixed/near-zero ``b0``) before the SVD, unless ``scale`` is given
    explicitly. This makes the singular values comparable across parameters
    with very different physical units/magnitudes (e.g. ``so`` ~5e4 vs
    ``npow`` ~0.6): each superparameter is then a combination of *relative*
    (fractional) perturbations rather than raw physical-unit perturbations.

    Parameters
    ----------
    ls_result : scipy.optimize.OptimizeResult
        Result of ``touchup_least_squares``.
    model : dict
        Model dict passed to ``touchup_least_squares`` (used only to recover
        ``len(model["afilt"])`` and parameter names/order).
    fix_b0 : bool, default False
        Must match the ``fix_b0`` used to produce ``ls_result``.
    scale : array-like or None
        Per-parameter column scale to apply before the SVD. Defaults to
        ``np.maximum(np.abs(ls_result.x), 1e-8)``.

    Returns
    -------
    loadings : pandas.DataFrame
        Shape (n_params, n_superparams). Each column is one right singular
        vector of the scaled Jacobian, i.e. one superparameter, expressed as
        a unit-norm combination of (scale-normalized) original parameters.
        Columns are ordered from best-constrained (``sp0``) to
        least-constrained (``sp{n-1}``), matching ``singular_values``.
    singular_values : pandas.DataFrame
        Columns ``singular_value`` and ``rel`` (ratio to the largest singular
        value). Small ``rel`` (e.g. < 1e-3 to 1e-2, depending on how much
        noise you're willing to tolerate) marks superparameters the data
        barely constrain -- directions you can move along (the "null space",
        loosely speaking -- it's a smooth spectrum, not a hard cutoff) while
        leaving the fit almost unchanged.
    scale : pandas.Series
        The per-parameter column scale actually used (either the ``scale``
        argument or the default ``|x|``), indexed like ``loadings``. Pass
        this to ``project_touchup_delta`` along with ``loadings`` -- the
        loadings live in scale-normalized (fractional) parameter space, so a
        raw physical-unit delta must be divided by this same scale before
        projecting onto them.

    Notes
    -----
    Same caveats as ``touchup_param_correlation``: local/asymptotic at the
    TRF optimum, and blind to the frozen front-spec geometry. To see whether
    a parameter shift between two fits (e.g. a fit window ending in 2024 vs.
    one extended into 2025) is "just" null-space movement, use
    ``project_touchup_delta`` and check whether it concentrates in the
    low-``rel`` columns.
    """
    names = _touchup_param_names(model, fix_b0=fix_b0)
    J = np.asarray(ls_result.jac, dtype=float)
    if scale is None:
        scale = np.maximum(np.abs(np.asarray(ls_result.x, dtype=float)), 1e-8)
    else:
        scale = np.asarray(scale, dtype=float)
    J_scaled = J * scale[np.newaxis, :]

    _, s, Vt = np.linalg.svd(J_scaled, full_matrices=False)
    V = Vt.T
    sp_names = [f"sp{k}" for k in range(len(s))]
    loadings = pd.DataFrame(V, index=names, columns=sp_names)
    singular_values = pd.DataFrame(
        {"singular_value": s, "rel": s / s[0] if s[0] > 0 else s}, index=sp_names
    )
    scale_series = pd.Series(scale, index=names)
    return loadings, singular_values, scale_series


def project_touchup_delta(model_a, model_b, loadings, scale, fix_b0: bool = False):
    """Project the parameter shift between two touch-up fits onto a set of
    superparameters from ``touchup_superparameters``.

    Intended use: fit the same model over two overlapping windows (e.g. one
    ending 2024, one extended through 2025), take ``loadings``/``scale`` from
    whichever fit's Jacobian you trust as the reference, and see whether the
    change in parameters is concentrated along the poorly-constrained
    superparameters (i.e. just wandering along the existing ridge as more
    data of a similar character are added) or has a real component along
    well-constrained directions (i.e. the new data are actually
    informative/conflicting, not just moving within the null space).

    Parameters
    ----------
    model_a, model_b : dict
        Canonical model dicts (e.g. ``model_ls`` from two separate
        ``touchup_least_squares`` calls) to difference as ``b - a``.
    loadings, scale : pandas.DataFrame, pandas.Series
        The ``loadings`` and ``scale`` returned together by
        ``touchup_superparameters``.
    fix_b0 : bool, default False
        Must match the ``fix_b0`` used for both touch-up fits and for the
        ``touchup_superparameters`` call that produced ``loadings``/``scale``.

    Returns
    -------
    pandas.Series
        Indexed like ``loadings.columns`` (``sp0..sp{n-1}``), the signed
        projection of the scale-normalized parameter delta onto each
        superparameter direction. Since ``loadings`` columns are orthonormal,
        the sum of squares of this Series equals the squared norm of the
        scale-normalized delta -- so ``proj**2`` sums up how much of the
        overall (relative) parameter shift lives in each superparameter,
        letting you compare how much falls in the low-``rel``
        (poorly-constrained) columns vs. the high-``rel`` ones.
    """
    names = _touchup_param_names(model_a, fix_b0=fix_b0)
    theta_a = pd.Series(_pack_touchup(model_a, fix_b0=fix_b0), index=names)
    theta_b = pd.Series(_pack_touchup(model_b, fix_b0=fix_b0), index=names)
    delta = (theta_b - theta_a).reindex(loadings.index)
    phi = delta / scale.reindex(loadings.index)
    return loadings.T.dot(phi)


def rotate_superparameters_toward(loadings, singular_values, target, columns=None, rel_threshold=None):
    """Rotate a cluster of superparameters to align 1 or more of them with a
    chosen target subspace, e.g. the tidal ``afiltN`` lags treated *as a
    unit* via their frequency response (see ``afilt_frequency_target_vectors``)
    rather than as individual taps.

    ``touchup_superparameters`` gives *one particular* orthonormal basis for
    each subspace of the (scaled) Jacobian's column space -- the SVD's
    default choice. When a group of superparameters has near-equal singular
    values (the flat/noisy tail of the spectrum), that choice is arbitrary:
    the Gauss-Newton curvature along any unit vector confined to that
    subspace is ``sum_i coeff_i**2 * singular_value_i**2`` regardless of
    which orthonormal basis you express it in (see Notes), so *any* rotation
    within the subspace is an equally-valid set of superparameters. This
    function picks the rotation, within a chosen cluster of columns, that
    maximizes overlap with a target subspace -- via the principal angles
    between the cluster's subspace and the target's subspace (Golub & Van
    Loan's ``CS`` decomposition; equivalent to canonical correlation analysis
    between the two subspaces).

    Parameters
    ----------
    loadings, singular_values : pandas.DataFrame
        As returned by ``touchup_superparameters``.
    target : list of str, or pandas.DataFrame / array-like
        Either a list of parameter names (a subset of ``loadings.index``,
        e.g. ``[f"afilt{k}" for k in range(13)]``) defining the target
        subspace as one coordinate axis per name, or an explicit
        ``(n_params, m)`` matrix/DataFrame of target combination vectors
        (indexed like ``loadings.index`` if a DataFrame) -- e.g. the
        real/imaginary tidal-frequency-response functionals of the afilt
        taps from ``afilt_frequency_target_vectors``, so the afilt block is
        targeted *as a unit* rather than tap-by-tap. Target columns need not
        be orthonormal or independent in scale; they are orthonormalized
        internally.
    columns : list of str or None
        Which superparameter columns (e.g. ``["sp14", ..., "sp19"]``) to
        rotate within. Required unless ``rel_threshold`` is given.
    rel_threshold : float or None
        If ``columns`` is not given, select all columns with
        ``singular_values["rel"] <= rel_threshold`` instead (i.e. the
        poorly-constrained tail below some cutoff).

    Returns
    -------
    rotated : pandas.DataFrame
        Shape (n_params, len(columns)), same index as ``loadings``. Columns
        ``rot0, rot1, ...`` span the exact same subspace as ``columns`` did,
        just re-expressed so the first ``min(len(columns), rank(target))``
        columns are ordered by decreasing alignment with ``target``
        (``rot0`` is the single combination, within the chosen cluster, that
        best emphasizes the target subspace). Remaining columns (if
        ``len(columns)`` exceeds the target's rank) are an arbitrary but
        valid orthonormal completion of the subspace, with no particular
        target alignment individually.
    summary : pandas.DataFrame
        Indexed like ``rotated.columns``. Columns:
          - ``alignment``: cosine of the principal angle between that
            rotated direction and the target subspace (1.0 = lies entirely
            within the target's span; 0.0 = orthogonal to it). Zero for the
            "leftover" completion columns beyond the target's rank.
          - ``effective_rel``: ``sqrt(sum(coeff_i**2 * rel_i**2))`` over the
            original columns' ``rel`` values -- a representative "how well
            constrained is this rotated direction" number, exact when the
            cluster is truly degenerate and approximate (a curvature-weighted
            blend) otherwise.

    Notes
    -----
    Write ``v = V_k @ u`` for unit ``u``, where ``V_k`` are the chosen
    (orthonormal) loading columns. Since ``V_k`` is a subset of the full
    right-singular-vector matrix ``V`` from ``touchup_superparameters`` (also
    orthonormal), ``V.T @ v`` is zero everywhere except at the chosen
    columns' positions, where it equals ``u``. So the curvature
    ``v.T @ (V @ diag(s**2) @ V.T) @ v`` collapses to ``sum(u**2 * s_k**2)``
    over just the chosen columns -- independent of the orthonormal basis
    ``u`` is expressed in. Rotating within the cluster is therefore always
    safe; mixing across very different singular values (i.e. choosing
    ``columns`` that aren't actually close in ``rel``) is not, since then a
    rotated direction's curvature blends a well-constrained and a poorly-
    constrained direction together, which can be misleading if read as "this
    whole direction is uncertain."
    """
    if columns is None:
        if rel_threshold is None:
            raise ValueError("Provide either `columns` or `rel_threshold`.")
        columns = singular_values.index[singular_values["rel"] <= rel_threshold].tolist()
        if not columns:
            raise ValueError(
                f"No superparameters with rel <= {rel_threshold}; lower rel_threshold "
                "or pass `columns` explicitly."
            )

    V_k = loadings[columns].to_numpy()  # (n_params, k), orthonormal columns
    rel_k = singular_values.loc[columns, "rel"].to_numpy()

    if isinstance(target, (list, tuple)) and all(isinstance(p, str) for p in target):
        target_params = list(target)
        missing = [p for p in target_params if p not in loadings.index]
        if missing:
            raise ValueError(f"target parameter names not found in loadings.index: {missing}")
        param_pos = {name: i for i, name in enumerate(loadings.index)}
        T_raw = np.zeros((len(loadings.index), len(target_params)))
        for j, p in enumerate(target_params):
            T_raw[param_pos[p], j] = 1.0
    elif isinstance(target, pd.DataFrame):
        T_raw = target.reindex(loadings.index).to_numpy(dtype=float)
        if np.isnan(T_raw).any():
            raise ValueError("target DataFrame has entries not aligned with loadings.index.")
    else:
        T_raw = np.asarray(target, dtype=float)
        if T_raw.shape[0] != len(loadings.index):
            raise ValueError(
                f"target has {T_raw.shape[0]} rows, expected {len(loadings.index)} "
                "(one per loadings.index entry)."
            )

    # Orthonormalize the target's columns (they may be raw, non-orthogonal
    # combination vectors, e.g. Re/Im at nearby frequencies) and drop any
    # numerically rank-deficient directions before computing principal angles.
    Ut, st, _ = np.linalg.svd(T_raw, full_matrices=False)
    rank = int(np.sum(st > st[0] * 1e-10)) if st.size and st[0] > 0 else 0
    if rank == 0:
        raise ValueError("target matrix is all-zero (or otherwise rank 0).")
    Tq = Ut[:, :rank]

    M = V_k.T @ Tq  # (k, rank) overlap between the cluster and the target subspace
    A, sigma, _Bt = np.linalg.svd(M, full_matrices=True)  # A: (k, k)
    V_rot = V_k @ A  # same subspace as V_k, rotated toward the target

    rot_names = [f"rot{i}" for i in range(V_rot.shape[1])]
    rotated = pd.DataFrame(V_rot, index=loadings.index, columns=rot_names)

    alignment = np.zeros(len(rot_names))
    alignment[: len(sigma)] = sigma
    effective_rel = np.sqrt((A ** 2).T @ (rel_k ** 2))
    summary = pd.DataFrame({"alignment": alignment, "effective_rel": effective_rel}, index=rot_names)
    return rotated, summary
