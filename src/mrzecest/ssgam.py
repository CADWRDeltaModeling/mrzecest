"""Self-similar GAM ("ssgam") tidal salinity model.

A monotone spline profile in normalized distance is sampled at a tidally
displaced, intrusion-scaled coordinate:

    L(t)  = c * (G_e(t) / g_ref)**b,  G_e = G (E/E_ref)**(-kappa)   centered-profile X2 (km); F(1) = anchor_ec
    xi(t) = (E(t)/E_ref)**(-gamma) * sum_k a_k z_T(t - l_k)  displacement (km), taps on
                                                             40h high-passed stage
    r(t)  = (x0 - xi(t)) / L(t)
    EC(t) = sb + exp(f(r(t)))                    or, with a saline ceiling So,
    EC(t) = sb + 1 / (exp(-f) + 1/(So - sb))     (saturates at So; ~unchanged where exp(f) << So)

``G`` is the antecedent outflow from :func:`mrzecest.ec_boundary.gcalc` driven
by area-adjusted NDO (no stratification term); ``memory_gamma != 1`` replaces that
memory law by the family in :mod:`mrzecest.memory_law` (0 = Monismith 2017,
prismatic). ``E`` is tidal energy (40h
low-pass of squared tidal stage); ``kappa > 0`` makes spring tides act like
less outflow on the intrusion length, ``gamma > 0`` makes the displacement grow
less than linearly with tidal amplitude. ``kappa = gamma = 0`` (the default)
removes energy.
``f`` is a B-spline with
non-increasing coefficients (so ``f`` is monotone non-increasing everywhere)
and is continued linearly beyond its boundary knots. Positive ``xi`` moves
the profile upstream, so the station samples saltier water.

A multi-station model shares everything above except ``x0`` and the taps: the
reference station's are the top-level ``x_station_km``/``afilt`` and the others
are in ``model['stations']`` (see :func:`station_models`).
"""

import numpy as np
import pandas as pd
import yaml
from scipy.interpolate import BSpline

from mrzecest.ec_boundary import build_common_features, gcalc, ndo_mod
from mrzecest.memory_law import g_kernel_memory, memory_m

TIDE_MODEL = "ssgam"
PAD = pd.Timedelta("9D")

_REQUIRED = (
    "sb", "area_coef", "beta_log10", "g0", "filter_setup", "afilt", "x_station_km",
    "x2_exponent", "x2_scale_km", "g_ref", "anchor_ec", "spline_degree", "knots", "coefs",
)
# models fitted before the energy terms carry none of these keys
ENERGY_DEFAULTS = {"energy_ref": 1.0, "energy_g_exponent": 0.0, "energy_xi_exponent": 0.0}
# 1 = the g-model's memory law; models without the key use it
MEMORY_GAMMA_DEFAULT = 1.0


def profile_bounds(knots, degree):
    """Boundary knots ``(lo, hi)`` of the spline's base interval."""
    return float(knots[degree]), float(knots[-degree - 1])


def basis_at(x, knots, degree):
    """Dense B-spline design matrix at ``x`` (must lie within the boundary knots)."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    return BSpline.design_matrix(x, np.asarray(knots, dtype=float), degree).toarray()


def coefs_from_phi(phi, basis_at_anchor, log_anchor):
    """Non-increasing B-spline coefficients with ``f(1) = log_anchor``.

    ``theta_j = theta_1 - sum_{i<j} exp(phi_i)``; because the basis sums to one
    inside the base interval, ``theta_1 = log_anchor + B(1) . drop`` enforces the
    anchor exactly.

    Parameters
    ----------
    phi : array-like, shape (n_basis - 1,)
        Log decrements between successive coefficients.
    basis_at_anchor : numpy.ndarray, shape (n_basis,)
        Basis functions evaluated at ``r = 1``.
    log_anchor : float
        ``log(anchor_ec - sb)``.

    Returns
    -------
    numpy.ndarray, shape (n_basis,)
    """
    drop = np.concatenate(([0.0], np.cumsum(np.exp(np.asarray(phi, dtype=float)))))
    return log_anchor + float(basis_at_anchor @ drop) - drop


def phi_from_coefs(coefs):
    """Inverse of :func:`coefs_from_phi` (anchor aside); coefs must strictly decrease."""
    inc = -np.diff(np.asarray(coefs, dtype=float))
    if not (inc > 0.0).all():
        raise ValueError("coefs must be strictly decreasing to convert to phi")
    return np.log(inc)


def profile_ec(f, sb, ocean_ec=None):
    """EC from the log profile ``f``: ``sb + exp(f)``, or saturating at ``ocean_ec`` if given.

    With a ceiling ``So`` the excess over ``sb`` is the harmonic combination
    ``1 / (exp(-f) + 1/(So - sb))``, which is monotone in ``f``, close to ``exp(f)``
    on the fresh side and tends to ``So`` as ``f`` grows.
    """
    f = np.asarray(f, dtype=float)
    if ocean_ec is None:
        with np.errstate(over="ignore"):
            return sb + np.exp(f)
    with np.errstate(over="ignore"):
        return sb + 1.0 / (np.exp(-f) + 1.0 / (float(ocean_ec) - sb))


def log_anchor_target(anchor_ec, sb, ocean_ec=None):
    """Value of ``f(1)`` for which :func:`profile_ec` returns ``anchor_ec``."""
    if ocean_ec is None:
        return float(np.log(anchor_ec - sb))
    if not float(ocean_ec) > anchor_ec:
        raise ValueError(f"ocean_ec must exceed anchor_ec, got {ocean_ec}")
    return float(-np.log(1.0 / (anchor_ec - sb) - 1.0 / (float(ocean_ec) - sb)))


def eval_log_profile(r, knots, coefs, degree=3):
    """``f(r)``: the B-spline inside the boundary knots, linear continuation outside."""
    r = np.asarray(r, dtype=float)
    lo, hi = profile_bounds(knots, degree)
    spl = BSpline(np.asarray(knots, dtype=float), np.asarray(coefs, dtype=float), degree)
    d = spl.derivative()
    f = spl(np.clip(r, lo, hi))
    f = f + np.where(r < lo, float(d(lo)) * (r - lo), 0.0)
    f = f + np.where(r > hi, float(d(hi)) * (r - hi), 0.0)
    return f


def ssgam_kernel(g, xi, *, x_station_km, x2_scale_km, x2_exponent, g_ref, sb, knots, coefs,
                 spline_degree=3, energy=None, energy_ref=1.0, energy_g_exponent=0.0,
                 energy_xi_exponent=0.0, ocean_ec=None):
    """EC, normalized coordinate ``r`` and intrusion scale ``L`` (km).

    Parameters
    ----------
    g : array-like
        Antecedent outflow (cfs), positive.
    xi : array-like
        Tidal displacement (km) from the stage taps, positive upstream.
    x_station_km, x2_scale_km, x2_exponent, g_ref : float
        ``x0``, ``c``, ``b`` and the reference flow of ``L = c (G/g_ref)**b``.
    sb : float
        Fresh end-member EC (uS/cm).
    knots, coefs : array-like
        B-spline knot vector and coefficients of ``f = log(EC - sb)``.
    spline_degree : int, default 3
    energy : array-like or None
        Tidal energy (ft^2), positive; required if an energy exponent is nonzero.
    energy_ref : float
        Reference energy ``E_ref``.
    energy_g_exponent : float
        ``kappa``: ``L`` uses ``G (E/E_ref)**(-kappa)`` in place of ``G``.
    energy_xi_exponent : float
        ``gamma``: ``xi`` is multiplied by ``(E/E_ref)**(-gamma)``.
    ocean_ec : float or None
        Saline ceiling (uS/cm); see :func:`profile_ec`. None: no ceiling.

    Returns
    -------
    ec, r, L : numpy.ndarray
    """
    g = np.asarray(g, dtype=float)
    xi = np.asarray(xi, dtype=float)
    if energy_g_exponent != 0.0 or energy_xi_exponent != 0.0:
        if energy is None:
            raise ValueError("energy is required when an energy exponent is nonzero")
        e = np.asarray(energy, dtype=float) / energy_ref
        g = g * np.power(e, -energy_g_exponent)
        xi = xi * np.power(e, -energy_xi_exponent)
    L = x2_scale_km * np.power(g / g_ref, x2_exponent)
    r = (x_station_km - xi) / L
    ec = profile_ec(eval_log_profile(r, knots, coefs, spline_degree), sb, ocean_ec)
    return ec, r, L


def kernel_args(model):
    """Keyword arguments of :func:`ssgam_kernel` (except ``energy``) taken from a model dict."""
    args = {k: model[k] for k in ("x_station_km", "x2_scale_km", "x2_exponent", "g_ref", "sb",
                                  "knots", "coefs", "spline_degree")}
    args.update({k: float(model.get(k, v)) for k, v in ENERGY_DEFAULTS.items()})
    args["ocean_ec"] = model.get("ocean_ec")
    return args


def ssgam_g(ctx, beta_log10, area_coef, g0, memory_gamma=MEMORY_GAMMA_DEFAULT, x2_exponent=None,
            g_ref=None):
    """Area-adjusted NDO and antecedent outflow G on ``ctx['eval_index']``.

    Parameters
    ----------
    ctx : dict
        Output of :func:`mrzecest.ec_boundary.build_common_features`.
    beta_log10, area_coef, g0 : float
        g-model rate, storage area coefficient and initial G (cfs).
    memory_gamma : float, default 1
        Memory-law exponent (see :mod:`mrzecest.memory_law`); 1 is the g-model
        (:func:`mrzecest.ec_boundary.gcalc`), 0 is Monismith's prismatic law.
    x2_exponent, g_ref : float, optional
        ``p`` and ``Q0`` of the memory law; required when ``memory_gamma != 1``.

    Returns
    -------
    g, q : numpy.ndarray
    """
    q = ndo_mod(ctx["ndo"], ctx["d_elev_filt"], area_coef, None, 0.0)
    if float(memory_gamma) == 1.0:
        g = gcalc(q, log10beta=beta_log10, g0=g0).to_numpy(dtype=float)
    else:
        if x2_exponent is None or g_ref is None:
            raise ValueError("memory_gamma != 1 needs x2_exponent and g_ref")
        g = g_kernel_memory(q.squeeze().to_numpy(dtype=float), 10.0 ** float(beta_log10), g0,
                            ctx["dt"].total_seconds(), g_ref, memory_m(x2_exponent, memory_gamma))
    return g, q.squeeze().to_numpy(dtype=float)


def model_g(ctx, model, beta_log10=None):
    """:func:`ssgam_g` with the flow-chain settings of ``model`` (``beta_log10`` may be overridden)."""
    return ssgam_g(ctx, model["beta_log10"] if beta_log10 is None else beta_log10, model["area_coef"],
                   model["g0"], memory_gamma=float(model.get("memory_gamma", MEMORY_GAMMA_DEFAULT)),
                   x2_exponent=model["x2_exponent"], g_ref=model["g_ref"])


def validate_ssgam_model(model):
    """Fail-fast validation of an ssgam model dict."""
    missing = [k for k in _REQUIRED if k not in model]
    if missing:
        raise ValueError(f"ssgam model missing keys: {missing}")
    if model.get("tide_model", TIDE_MODEL) != TIDE_MODEL:
        raise ValueError(f"tide_model must be {TIDE_MODEL!r}, got {model['tide_model']!r}")
    sb = float(model["sb"])
    if not sb > 0.0:
        raise ValueError(f"sb must be > 0, got {sb}")
    if not float(model["anchor_ec"]) > sb:
        raise ValueError("anchor_ec must exceed sb")
    if not float(model["x2_exponent"]) < 0.0:
        raise ValueError(f"x2_exponent must be < 0, got {model['x2_exponent']}")
    for k in ("x_station_km", "x2_scale_km", "g_ref", "g0"):
        if not float(model[k]) > 0.0:
            raise ValueError(f"{k} must be > 0, got {model[k]}")
    deg = int(model["spline_degree"])
    knots = np.asarray(model["knots"], dtype=float)
    coefs = np.asarray(model["coefs"], dtype=float)
    if knots.size != coefs.size + deg + 1:
        raise ValueError(f"len(knots)={knots.size} must equal len(coefs)+degree+1={coefs.size + deg + 1}")
    if (np.diff(knots) < 0.0).any():
        raise ValueError("knots must be non-decreasing")
    if (np.diff(coefs) > 0.0).any():
        raise ValueError("coefs must be non-increasing (monotone profile)")
    lo, hi = profile_bounds(knots, deg)
    if not lo < 1.0 < hi:
        raise ValueError(f"anchor r=1 must lie inside the boundary knots [{lo}, {hi}]")
    fs = model["filter_setup"]
    if len(model["afilt"]) != int(fs["filter_length"]):
        raise ValueError(f"afilt length {len(model['afilt'])} != filter_length {fs['filter_length']}")
    if not float(model.get("energy_ref", 1.0)) > 0.0:
        raise ValueError(f"energy_ref must be > 0, got {model['energy_ref']}")
    if not np.isfinite(float(model.get("memory_gamma", MEMORY_GAMMA_DEFAULT))):
        raise ValueError(f"memory_gamma must be finite, got {model['memory_gamma']}")
    if model.get("ocean_ec") is not None and not float(model["ocean_ec"]) > float(model["anchor_ec"]):
        raise ValueError(f"ocean_ec must exceed anchor_ec, got {model['ocean_ec']}")
    if model.get("reference_station", "mrz") in model.get("stations", {}):
        raise ValueError(f"reference station {model.get('reference_station', 'mrz')!r} is also in stations")
    for name, st in model.get("stations", {}).items():
        missing = [k for k in ("x_station_km", "afilt") if k not in st]
        if missing:
            raise ValueError(f"station {name!r} missing keys: {missing}")
        if not float(st["x_station_km"]) > 0.0:
            raise ValueError(f"station {name!r}: x_station_km must be > 0, got {st['x_station_km']}")
        if len(st["afilt"]) != int(fs["filter_length"]):
            raise ValueError(f"station {name!r}: afilt length {len(st['afilt'])} != filter_length "
                             f"{fs['filter_length']}")


def station_models(model):
    """Single-station model dicts, keyed by station name, from a (multi-)station model.

    The model's own ``x_station_km`` and ``afilt`` belong to the reference station
    (``model['reference_station']``, default ``'mrz'``); ``model['stations']`` holds
    the others. Everything else (flow chain, profile, energy terms) is common, so each
    returned dict works with :func:`ec_est_ssgam` and :func:`ssgam_kernel` unchanged.

    Returns
    -------
    dict of str to dict
        Reference station first.
    """
    common = {k: v for k, v in model.items() if k not in ("stations", "reference_station")}
    out = {model.get("reference_station", "mrz"): common}
    for name, st in model.get("stations", {}).items():
        out[name] = dict(common, x_station_km=float(st["x_station_km"]),
                         afilt=[float(a) for a in st["afilt"]])
    return out


def rescale_station(model, x_station_km):
    """Copy of ``model`` with the station moved to ``x_station_km``, predictions unchanged.

    ``c`` and the taps scale with ``x_station_km``, so ``r = (x - xi)/L`` is invariant.

    Parameters
    ----------
    model : dict
        Validated ssgam model dict.
    x_station_km : float
        New station distance from the Golden Gate (km), > 0.

    Returns
    -------
    dict
    """
    if not x_station_km > 0.0:
        raise ValueError(f"x_station_km must be > 0, got {x_station_km}")
    if model.get("stations"):
        raise ValueError("rescale_station applies to single-station models")
    s = float(x_station_km) / float(model["x_station_km"])
    out = dict(model)
    out["x_station_km"] = float(x_station_km)
    out["x2_scale_km"] = float(model["x2_scale_km"]) * s
    out["afilt"] = [float(a) * s for a in model["afilt"]]
    return out


def rescale_exponent(model, x2_exponent):
    """Copy of ``model`` at intrusion exponent ``x2_exponent``, as a warm start.

    With ``p = x2_exponent / b``, ``c`` is set so the centered coordinate becomes
    ``r**p`` (exact without tide, so the anchor flow is unchanged), the taps scale by
    ``p`` (first order in ``xi/x``), and the knots map to ``knots**p`` with the
    coefficients shifted to restore the anchor, which approximates ``F(r**(1/p))``.
    Energy exponents are unchanged.
    A single station cannot distinguish the result from ``model``; with several
    stations at fixed distances it is a different model.

    Parameters
    ----------
    model : dict
        Validated single-station ssgam model dict.
    x2_exponent : float
        New exponent ``b``, < 0.

    Returns
    -------
    dict
    """
    if not x2_exponent < 0.0:
        raise ValueError(f"x2_exponent must be < 0, got {x2_exponent}")
    if model.get("stations"):
        raise ValueError("rescale_exponent applies to single-station models")
    p = float(x2_exponent) / float(model["x2_exponent"])
    x = float(model["x_station_km"])
    out = dict(model)
    out["x2_exponent"] = float(x2_exponent)
    out["x2_scale_km"] = x * (float(model["x2_scale_km"]) / x) ** p
    out["afilt"] = [float(a) * p for a in model["afilt"]]
    out["knots"] = [float(k) ** p for k in model["knots"]]
    coefs = np.asarray(model["coefs"], dtype=float)
    deg = int(model["spline_degree"])
    # warped knots move f(1); a constant shift restores the anchor (the basis sums to one)
    f1 = eval_log_profile(np.array([1.0]), out["knots"], coefs, deg)[0]
    shift = log_anchor_target(float(model["anchor_ec"]), float(model["sb"]), model.get("ocean_ec")) - f1
    out["coefs"] = [float(c) for c in coefs + shift]
    validate_ssgam_model(out)
    return out


def is_ssgam_yaml(path):
    """True if the model YAML at ``path`` declares ``tide: model: ssgam``."""
    with open(path) as stream:
        cfg = yaml.safe_load(stream)
    return isinstance(cfg, dict) and (cfg.get("tide") or {}).get("model") == TIDE_MODEL


def read_ssgam_yaml(path):
    """Read an ssgam model YAML into a validated model dict."""
    with open(path) as stream:
        cfg = yaml.safe_load(stream)
    fs = cfg["filter_setup"]
    tide = cfg["tide"]
    if tide.get("model") != TIDE_MODEL:
        raise ValueError(f"{path} is not an ssgam model (tide.model={tide.get('model')!r})")
    model = {
        "tide_model": TIDE_MODEL,
        "sb": float(cfg["constants"]["sb_uS_cm"]),
        "area_coef": float(cfg["physics"]["area_coef"]),
        "beta_log10": float(cfg["g_model"]["beta_log10"]),
        "g0": float(cfg["g_model"]["g0"]),
        "memory_gamma": float(cfg["g_model"].get("memory_gamma", MEMORY_GAMMA_DEFAULT)),
        "filter_setup": {
            "dt": str(fs["dt"]),
            "k0": int(fs["k0"]),
            "filter_length": int(fs["filter_length"]),
            "centering": str(fs.get("centering", "causal")),
        },
        "afilt": [float(a) for a in fs["afilt"]],
        "x_station_km": float(tide["x_station_km"]),
        "x2_exponent": float(tide["x2_exponent"]),
        "x2_scale_km": float(tide["x2_scale_km"]),
        "g_ref": float(tide["g_ref"]),
        "anchor_ec": float(tide["anchor_ec"]),
        "spline_degree": int(tide["spline_degree"]),
        "knots": [float(k) for k in tide["knots"]],
        "coefs": [float(c) for c in tide["coefs"]],
        **{k: float(tide.get(k, v)) for k, v in ENERGY_DEFAULTS.items()},
    }
    if tide.get("ocean_ec") is not None:
        model["ocean_ec"] = float(tide["ocean_ec"])
    if cfg.get("stations"):
        model["reference_station"] = str(cfg.get("reference_station", "mrz"))
        model["stations"] = {
            str(name): {"x_station_km": float(st["x_station_km"]),
                        "afilt": [float(a) for a in st["afilt"]]}
            for name, st in cfg["stations"].items()
        }
    validate_ssgam_model(model)
    return model


def write_ssgam_yaml(model, path):
    """Write an ssgam model dict to YAML."""
    validate_ssgam_model(model)
    fs = model["filter_setup"]
    out = {
        "version": 1,
        "constants": {"sb_uS_cm": float(model["sb"])},
        "filter_setup": {
            "dt": str(fs["dt"]),
            "k0": int(fs["k0"]),
            "filter_length": int(fs["filter_length"]),
            "centering": str(fs.get("centering", "causal")),
            "afilt": [float(a) for a in model["afilt"]],
        },
        "g_model": {"beta_log10": float(model["beta_log10"]), "g0": float(model["g0"])},
        "physics": {"area_coef": float(model["area_coef"])},
        "tide": {
            "model": TIDE_MODEL,
            "x_station_km": float(model["x_station_km"]),
            "x2_exponent": float(model["x2_exponent"]),
            "x2_scale_km": float(model["x2_scale_km"]),
            "g_ref": float(model["g_ref"]),
            "anchor_ec": float(model["anchor_ec"]),
            "spline_degree": int(model["spline_degree"]),
            "knots": [float(k) for k in model["knots"]],
            "coefs": [float(c) for c in model["coefs"]],
            **{k: float(model.get(k, v)) for k, v in ENERGY_DEFAULTS.items()},
        },
    }
    if float(model.get("memory_gamma", MEMORY_GAMMA_DEFAULT)) != MEMORY_GAMMA_DEFAULT:
        out["g_model"]["memory_gamma"] = float(model["memory_gamma"])
    if model.get("ocean_ec") is not None:
        out["tide"]["ocean_ec"] = float(model["ocean_ec"])
    if model.get("stations"):
        out["reference_station"] = str(model.get("reference_station", "mrz"))
        out["stations"] = {
            name: {"x_station_km": float(st["x_station_km"]), "afilt": [float(a) for a in st["afilt"]]}
            for name, st in model["stations"].items()
        }
    with open(path, "w") as stream:
        yaml.safe_dump(out, stream, sort_keys=False, default_flow_style=False)


def ec_est_ssgam(ndo, elev, model, start=None, end=None, return_components=False):
    """Estimate Martinez EC with the ssgam model.

    Parameters
    ----------
    ndo, elev : pandas.Series or pandas.DataFrame
        Regular NDO (cfs) and stage (ft); same contract as
        :func:`mrzecest.ec_boundary.ec_est` (elev padded by 9 days).
    model : dict
        Validated ssgam model dict (see :func:`read_ssgam_yaml`).
    start, end : timestamp-like, optional
        Evaluation window inside the NDO index.
    return_components : bool, default False
        Also return a DataFrame with ``g``, ``z_sum`` (= effective xi, km),
        ``energy``, ``q``, ``x2_km`` (= L), ``r`` and ``ec``.

    Returns
    -------
    ec : pandas.Series
    components : pandas.DataFrame, only if ``return_components``
    """
    validate_ssgam_model(model)
    ctx = build_common_features(ndo=ndo, elev=elev, filter_setup=model["filter_setup"], pad=PAD,
                                start=start, end=end)
    g, q = model_g(ctx, model)
    xi = ctx["Z"].to_numpy(dtype=float) @ np.asarray(model["afilt"], dtype=float)
    energy = ctx["energy"].squeeze().to_numpy(dtype=float)
    kargs = kernel_args(model)
    ec, r, L = ssgam_kernel(g, xi, energy=energy, **kargs)
    idx = ctx["eval_index"]
    ec_s = pd.Series(ec, index=idx, name="ec")
    if return_components:
        xi_eff = kargs["x_station_km"] - r * L
        comp = pd.DataFrame({"g": g, "z_sum": xi_eff, "energy": energy, "q": q, "x2_km": L, "r": r,
                             "ec": ec}, index=idx)
        return ec_s, comp
    return ec_s
