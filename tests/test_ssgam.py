import numpy as np
import pandas as pd
import pytest

from mrzecest.ec_boundary import ec_est_yaml
from mrzecest.ssgam import (
    basis_at, coefs_from_phi, eval_log_profile, log_anchor_target, phi_from_coefs, profile_ec,
    read_ssgam_yaml, rescale_exponent, rescale_station, ssgam_kernel, station_models,
    validate_ssgam_model, write_ssgam_yaml,
)

SB = 200.0
ANCHOR = 2640.0
DEG = 3
KNOTS = np.concatenate([np.full(4, 0.4), [0.8, 1.1, 1.4], np.full(4, 2.0)])
PHI = np.log([0.3, 0.5, 0.8, 1.0, 0.9, 0.6])


def _coefs():
    return coefs_from_phi(PHI, basis_at(1.0, KNOTS, DEG)[0], np.log(ANCHOR - SB))


def _model():
    return {
        "tide_model": "ssgam", "sb": SB, "area_coef": -4.0e9, "beta_log10": 10.1, "g0": 5000.0,
        "filter_setup": {"dt": "3h", "k0": 6, "filter_length": 13, "centering": "causal"},
        "afilt": [0.1 * (-1) ** k for k in range(13)],
        "x_station_km": 54.0, "x2_exponent": -0.11, "x2_scale_km": 60.0, "g_ref": 1.0e4,
        "anchor_ec": ANCHOR, "spline_degree": DEG, "knots": KNOTS.tolist(), "coefs": _coefs().tolist(),
    }


def test_coefs_monotone_and_anchored():
    coefs = _coefs()
    assert (np.diff(coefs) < 0).all()
    f1 = eval_log_profile(np.array([1.0]), KNOTS, coefs, DEG)[0]
    assert SB + np.exp(f1) == pytest.approx(ANCHOR, rel=1e-12)
    np.testing.assert_allclose(phi_from_coefs(coefs), PHI, rtol=1e-12)


def test_profile_monotone_with_linear_tails():
    coefs = _coefs()
    r = np.linspace(0.0, 3.0, 3001)
    f = eval_log_profile(r, KNOTS, coefs, DEG)
    assert (np.diff(f) <= 1e-12).all()
    tail = r > 2.0
    slopes = np.diff(f[tail]) / np.diff(r[tail])
    np.testing.assert_allclose(slopes, slopes[0], rtol=1e-9)
    edge = eval_log_profile(np.array([2.0 - 1e-9, 2.0 + 1e-9]), KNOTS, coefs, DEG)
    assert edge[1] == pytest.approx(edge[0], abs=1e-6)


def test_tide_equals_modified_g():
    """S(G, xi) = H(G (1 - xi/X0)**(-1/b)) with H(G) = S(G, 0)."""
    m = _model()
    kw = {k: m[k] for k in ("x_station_km", "x2_scale_km", "x2_exponent", "g_ref", "sb", "knots", "coefs",
                            "spline_degree")}
    g = np.array([3000.0, 10000.0, 40000.0, 120000.0])
    xi = np.array([-6.0, 3.0, 5.0, -2.0])
    ec, _, _ = ssgam_kernel(g, xi, **kw)
    g_eff = g * (1.0 - xi / m["x_station_km"]) ** (-1.0 / m["x2_exponent"])
    ec_eff, _, _ = ssgam_kernel(g_eff, np.zeros_like(xi), **kw)
    np.testing.assert_allclose(ec, ec_eff, rtol=1e-10)
    # upstream displacement is saltier
    ec_up, _, _ = ssgam_kernel(g, xi + 1.0, **kw)
    assert (ec_up > ec).all()


def test_yaml_roundtrip_and_ec_est(tmp_path):
    m = _model()
    fn = tmp_path / "model_ssgam.yaml"
    write_ssgam_yaml(m, fn)
    back = read_ssgam_yaml(fn)
    for k, v in m.items():
        if isinstance(v, (list, np.ndarray)):
            np.testing.assert_allclose(back[k], v)
        else:
            assert back[k] == v

    start, end, pad = pd.Timestamp("2004-02-01"), pd.Timestamp("2004-04-01"), pd.Timedelta("9D")
    idx_ndo = pd.date_range(start, end, freq="1h")
    idx_elev = pd.date_range(start - pad, end + pad, freq="1h")
    th = (idx_elev - idx_elev[0]).total_seconds().values / 3600.0
    elev = pd.Series(2.0 * np.sin(2 * np.pi * th / 12.42) + np.sin(2 * np.pi * th / 24.0), index=idx_elev)
    ndo = pd.Series(10000.0 + 5000.0 * np.sin(np.arange(len(idx_ndo)) / 500.0), index=idx_ndo)
    ec, comp = ec_est_yaml(ndo, elev, str(fn), return_components=True)
    assert np.isfinite(ec.to_numpy()).all()
    assert (ec.to_numpy() > SB).all()
    np.testing.assert_allclose(comp["ec"].to_numpy(), ec.to_numpy())


def test_fit_recovers_synthetic(tmp_path):
    from mrzecest.ssgam import ec_est_ssgam
    from mrzecest.ssgam_fit import fit_ssgam

    truth = _model()
    start, end, pad = pd.Timestamp("2004-02-01"), pd.Timestamp("2004-05-01"), pd.Timedelta("9D")
    idx_ndo = pd.date_range(start, end, freq="1h")
    idx_elev = pd.date_range(start - pad, end + pad, freq="1h")
    th = (idx_elev - idx_elev[0]).total_seconds().values / 3600.0
    elev = pd.Series(2.0 * np.sin(2 * np.pi * th / 12.42) + np.sin(2 * np.pi * th / 24.0), index=idx_elev)
    ndo = pd.Series(9000.0 + 6000.0 * np.sin(np.arange(len(idx_ndo)) / 300.0), index=idx_ndo)
    obs = ec_est_ssgam(ndo, elev, truth)

    seed = dict(truth, tide_model="dsg", afilt=[-0.8 * a for a in truth["afilt"]])
    model, result = fit_ssgam(seed, ndo, elev, obs, start=start, end=end, x2_exponent=-0.11,
                              n_basis=7, beta_bounds=(9.5, 11.5))
    fit = ec_est_ssgam(ndo, elev, model)
    rms = float(np.sqrt(np.mean((fit - obs) ** 2)))
    # recovery is the target; the optimizer may stop on its evaluation budget before its tolerances
    assert result.status >= 0
    assert rms < 0.02 * float(obs.std())


def _kernel_kw(m):
    return {k: m[k] for k in ("x_station_km", "x2_scale_km", "x2_exponent", "g_ref", "sb", "knots", "coefs",
                              "spline_degree")}


def test_rescale_station_preserves_predictions():
    m = _model()
    m2 = rescale_station(m, 56.0)
    g = np.array([3000.0, 10000.0, 40000.0])
    xi = np.array([-4.0, 2.0, 5.0])
    ec, r, _ = ssgam_kernel(g, xi, **_kernel_kw(m))
    ec2, r2, _ = ssgam_kernel(g, xi * 56.0 / 54.0, **_kernel_kw(m2))
    np.testing.assert_allclose(ec2, ec, rtol=1e-12)
    np.testing.assert_allclose(r2, r, rtol=1e-12)
    with pytest.raises(ValueError):
        rescale_station(m, 0.0)


def test_rescale_exponent_maps_coordinate():
    m = _model()
    m2 = rescale_exponent(m, -0.18)
    p = -0.18 / -0.11
    g = np.array([3000.0, 10000.0, 40000.0, 120000.0])
    xi = np.zeros_like(g)
    _, r, _ = ssgam_kernel(g, xi, **_kernel_kw(m))
    ec2, r2, _ = ssgam_kernel(g, xi, **_kernel_kw(m2))
    np.testing.assert_allclose(r2, r**p, rtol=1e-12)
    np.testing.assert_allclose(m2["afilt"], np.asarray(m["afilt"]) * p)
    g_star = m["g_ref"] * (m["x_station_km"] / m["x2_scale_km"]) ** (1.0 / m["x2_exponent"])
    assert ssgam_kernel(np.array([g_star]), np.zeros(1), **_kernel_kw(m2))[0][0] == pytest.approx(ANCHOR)
    assert (np.diff(ec2) < 0).all()
    with pytest.raises(ValueError):
        rescale_exponent(m, 0.1)


def test_energy_terms_in_kernel():
    kw = _kernel_kw(_model())
    g = np.full(4, 8000.0)
    xi = np.array([-4.0, 4.0, -4.0, 4.0])
    e = np.array([0.5, 0.5, 2.0, 2.0])
    base, _, _ = ssgam_kernel(g, xi, **kw)
    np.testing.assert_allclose(ssgam_kernel(g, xi, energy=e, energy_ref=1.0, **kw)[0], base)
    with pytest.raises(ValueError):
        ssgam_kernel(g, xi, energy_xi_exponent=0.2, **kw)
    # kappa > 0: springs (E > E_ref) act like less outflow -> saltier; neaps fresher
    ec_k, _, _ = ssgam_kernel(g, xi, energy=e, energy_ref=1.0, energy_g_exponent=0.3, **kw)
    assert (ec_k[2:] > base[2:]).all() and (ec_k[:2] < base[:2]).all()
    ec_eq, _, _ = ssgam_kernel(g * e**-0.3, xi, **kw)
    np.testing.assert_allclose(ec_k, ec_eq, rtol=1e-12)
    # gamma > 0: displacement shrinks at springs and grows at neaps
    _, r_g, L_g = ssgam_kernel(g, xi, energy=e, energy_ref=1.0, energy_xi_exponent=0.5, **kw)
    xi_eff = kw["x_station_km"] - r_g * L_g
    np.testing.assert_allclose(xi_eff, xi * e**-0.5)


def _spring_neap_inputs():
    start, end, pad = pd.Timestamp("2004-02-01"), pd.Timestamp("2004-05-01"), pd.Timedelta("9D")
    idx_ndo = pd.date_range(start, end, freq="1h")
    idx_elev = pd.date_range(start - pad, end + pad, freq="1h")
    th = (idx_elev - idx_elev[0]).total_seconds().values / 3600.0
    amp = 1.0 + 0.5 * np.sin(2 * np.pi * th / (14.77 * 24.0))
    elev = pd.Series(amp * (2.0 * np.sin(2 * np.pi * th / 12.42) + np.sin(2 * np.pi * th / 24.0)),
                     index=idx_elev)
    ndo = pd.Series(9000.0 + 6000.0 * np.sin(np.arange(len(idx_ndo)) / 300.0), index=idx_ndo)
    return ndo, elev, start, end


def test_energy_yaml_roundtrip_and_fit_recovers_exponents(tmp_path):
    from mrzecest.ssgam import ec_est_ssgam
    from mrzecest.ssgam_fit import fit_ssgam

    truth = dict(_model(), energy_ref=2.5, energy_g_exponent=0.3, energy_xi_exponent=0.3)
    fn = tmp_path / "energy.yaml"
    write_ssgam_yaml(truth, fn)
    back = read_ssgam_yaml(fn)
    for k in ("energy_ref", "energy_g_exponent", "energy_xi_exponent"):
        assert back[k] == truth[k]

    ndo, elev, start, end = _spring_neap_inputs()
    obs = ec_est_ssgam(ndo, elev, truth)
    seed = dict(truth, energy_g_exponent=0.0, energy_xi_exponent=0.0)
    model, result = fit_ssgam(seed, ndo, elev, obs, start=start, end=end, x2_exponent=-0.11, n_basis=7,
                              beta_bounds=(9.5, 11.5), fit_energy_g=True, fit_energy_xi=True,
                              energy_ref=2.5)
    assert result.success
    assert model["energy_g_exponent"] == pytest.approx(0.3, abs=0.05)
    assert model["energy_xi_exponent"] == pytest.approx(0.3, abs=0.05)


def test_profile_ec_ceiling():
    f = np.linspace(-5.0, 30.0, 701)
    ec = profile_ec(f, SB, 53000.0)
    assert (np.diff(ec) > 0.0).all() and ec.max() < 53000.0
    assert ec[-1] == pytest.approx(53000.0, rel=1e-6)
    np.testing.assert_allclose(profile_ec(f[:50], SB, 53000.0), profile_ec(f[:50], SB), rtol=1e-3)
    assert profile_ec(log_anchor_target(ANCHOR, SB, 53000.0), SB, 53000.0) == pytest.approx(ANCHOR, rel=1e-12)
    with pytest.raises(ValueError):
        log_anchor_target(ANCHOR, SB, 2000.0)


def _multi_model():
    m = dict(_model(), ocean_ec=53000.0, reference_station="mrz")
    m["stations"] = {"carqb": {"x_station_km": 45.0, "afilt": [1.2 * a for a in m["afilt"]]}}
    m["coefs"] = coefs_from_phi(PHI, basis_at(1.0, KNOTS, DEG)[0],
                                log_anchor_target(ANCHOR, SB, 53000.0)).tolist()
    return m


def test_multi_yaml_roundtrip_and_station_models(tmp_path):
    m = _multi_model()
    fn = tmp_path / "multi.yaml"
    write_ssgam_yaml(m, fn)
    back = read_ssgam_yaml(fn)
    assert back["ocean_ec"] == 53000.0 and back["reference_station"] == "mrz"
    assert back["stations"]["carqb"]["x_station_km"] == 45.0
    np.testing.assert_allclose(back["stations"]["carqb"]["afilt"], m["stations"]["carqb"]["afilt"])
    views = station_models(back)
    assert list(views) == ["mrz", "carqb"]
    assert views["carqb"]["x_station_km"] == 45.0 and views["mrz"]["x_station_km"] == 54.0
    for v in views.values():
        assert "stations" not in v and v["ocean_ec"] == 53000.0
        validate_ssgam_model(v)


def test_multi_validation_errors():
    m = _multi_model()
    bad = dict(m, stations={"mrz": m["stations"]["carqb"]})
    with pytest.raises(ValueError):
        validate_ssgam_model(bad)
    with pytest.raises(ValueError):
        validate_ssgam_model(dict(m, stations={"carqb": {"x_station_km": 45.0}}))
    with pytest.raises(ValueError):
        validate_ssgam_model(dict(m, ocean_ec=2000.0))


def test_fit_ssgam_rejects_seed_at_other_distance():
    from mrzecest.ssgam_fit import fit_ssgam

    ndo, elev, start, end = _spring_neap_inputs()
    seed = rescale_station(_model(), 56.0)
    with pytest.raises(ValueError, match="rescale_station"):
        fit_ssgam(seed, ndo, elev, ndo * 0.0 + 3000.0, start=start, end=end, x2_exponent=-0.11)


def test_fit_multi_recovers_synthetic():
    from mrzecest.ssgam import ec_est_ssgam
    from mrzecest.ssgam_fit import fit_ssgam_multi

    truth = _multi_model()
    start, end, pad = pd.Timestamp("2004-02-01"), pd.Timestamp("2004-05-01"), pd.Timedelta("9D")
    idx_ndo = pd.date_range(start, end, freq="1h")
    idx_elev = pd.date_range(start - pad, end + pad, freq="1h")
    th = (idx_elev - idx_elev[0]).total_seconds().values / 3600.0
    elev = pd.Series(2.0 * np.sin(2 * np.pi * th / 12.42) + np.sin(2 * np.pi * th / 24.0), index=idx_elev)
    ndo = pd.Series(30000.0 + 26000.0 * np.sin(np.arange(len(idx_ndo)) / 300.0), index=idx_ndo)
    obs = {s: ec_est_ssgam(ndo, elev, m) for s, m in station_models(truth).items()}
    obs["carqb"].iloc[500:900] = np.nan

    seed = {k: v for k, v in truth.items() if k not in ("stations", "reference_station", "ocean_ec")}
    seed.update(afilt=[0.9 * a for a in truth["afilt"]], x2_scale_km=1.05 * truth["x2_scale_km"])
    model, result = fit_ssgam_multi(seed, ndo, elev, obs, start=start, end=end,
                                    x_prior={"carqb": (46.0, 2.0)}, ocean_ec=53000.0,
                                    station_scale={"mrz": 1.0, "carqb": 1.1})
    assert result.status >= 0
    assert model["stations"]["carqb"]["x_station_km"] == pytest.approx(45.0, abs=0.5)
    for s, m in station_models(model).items():
        fit = ec_est_ssgam(ndo, elev, m)
        rms = float(np.sqrt(np.nanmean((fit - obs[s]) ** 2)))
        assert rms < 0.02 * float(obs[s].std()), s
