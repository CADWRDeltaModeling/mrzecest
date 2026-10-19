import numpy as np
import pytest

from mrzecest.ec_boundary import X2_EC_US_CM, ec_kernel, ec_kernel_dsg, so_from_x2, x2_from_mean_term
from mrzecest.ec_boundary_fit import _TOUCHUP_OUTER_KEYS, touchup_least_squares
from mrzecest.fitting_util import read_model_yaml, write_model_yaml

from .test_touchup import _config, _seed_model, _synthetic_inputs

SO, SB, B1, NPOW, XM, M = 60000.0, 200.0, -0.009, 0.52, 56.0, 7.0


def _y(ec):
    return np.log((ec - SB) / (SO - SB))


def test_dsg_without_tide_matches_mean_kernel():
    g = np.array([1.0, 5e3, 3e4, 1e5, 2e5])
    z = np.zeros_like(g)
    dsg = ec_kernel_dsg(g, z, 0.0, B1, NPOW, SO, SB, XM, M)
    gate = ec_kernel(g, z, 0.0, B1, NPOW, SO, SB, 2e4, 1e4)
    np.testing.assert_allclose(dsg[1:], gate[1:])


def test_dsg_tide_scales_mean_log_ratio():
    g = np.full(3, 7e4)
    xi = np.array([0.0, 5.0, -5.0])
    ec = ec_kernel_dsg(g, xi, 0.0, B1, NPOW, SO, SB, XM, M)
    y_mean = B1 * 7e4**NPOW
    np.testing.assert_allclose(_y(ec[1:]), y_mean * (1.0 + xi[1:] / XM) ** M)
    assert ec[1] < ec[2]  # landward displacement freshens
    assert np.all(ec[1:] < SO)


def test_dsg_unphysical_displacement_is_nan():
    ec = ec_kernel_dsg(np.full(2, 1e4), np.array([0.0, -XM]), 0.0, B1, NPOW, SO, SB, XM, M)
    assert np.isnan(ec[1])


def test_so_x2_off_matches_constant_so():
    g = np.array([1.0, 5e3, 3e4, 1e5])
    z = np.array([0.0, 2.0, -3.0, 1.0])
    base = ec_kernel_dsg(g, z, 0.0, B1, NPOW, SO, SB, XM, M)
    off = ec_kernel_dsg(g, z, 0.0, B1, NPOW, SO, SB, XM, M, 0.0, 0.0)
    np.testing.assert_array_equal(base[1:], off[1:])


def test_so_x2_keeps_isohaline_at_x2_and_flattens_landward_tail():
    tau = np.log((X2_EC_US_CM - SB) / (SO - SB))
    # g at which the mean term equals tau puts X2 at the station (EC = 2640 uS/cm)
    g_x2 = (tau / B1) ** (1.0 / NPOW)
    g = np.array([1.0, g_x2, 2e5])
    on = ec_kernel_dsg(g, np.zeros(3), 0.0, B1, NPOW, SO, SB, XM, M, 40.0, 3.0)
    off = ec_kernel_dsg(g, np.zeros(3), 0.0, B1, NPOW, SO, SB, XM, M)
    assert on[1] == pytest.approx(X2_EC_US_CM)
    assert off[1] == pytest.approx(X2_EC_US_CM)
    x2 = x2_from_mean_term(B1 * 2e5**NPOW, SO, SB, XM, M)
    assert x2 < XM  # high flow: station is landward of X2
    so_t = so_from_x2(x2, SO, 40.0, 3.0)
    assert SB < so_t < SO
    # (S-sb) = (2640-sb)**r * (So-sb)**(1-r) with r > 1: lower So -> saltier landward of X2
    assert on[2] > off[2]


def test_model_yaml_roundtrip_so_x2(tmp_path):
    model = _seed_model()
    model.update(tide_model="dsg", x_station_km=XM, profile_exponent=M,
                 so_x2_scale_km=40.0, so_x2_exponent=3.0)
    fn = tmp_path / "m.yaml"
    write_model_yaml(model, str(fn))
    back = read_model_yaml(str(fn))
    assert back["so_x2_scale_km"] == 40.0 and back["so_x2_exponent"] == 3.0


def test_x2_at_station_when_mean_is_isohaline():
    tau = np.log((X2_EC_US_CM - SB) / (SO - SB))
    assert x2_from_mean_term(tau, SO, SB, XM, M) == pytest.approx(XM)
    assert x2_from_mean_term(2.0 * tau, SO, SB, XM, M) < XM  # fresher -> X2 seaward


def test_model_yaml_roundtrip_dsg(tmp_path):
    model = _seed_model()
    model.update(tide_model="dsg", x_station_km=XM, profile_exponent=M)
    fn = tmp_path / "m.yaml"
    write_model_yaml(model, str(fn))
    back = read_model_yaml(str(fn))
    assert back["tide_model"] == "dsg"
    assert back["x_station_km"] == XM and back["profile_exponent"] == M


def test_model_yaml_defaults_to_gate(tmp_path):
    fn = tmp_path / "m.yaml"
    write_model_yaml(_seed_model(), str(fn))
    assert read_model_yaml(str(fn))["tide_model"] == "gate"


def test_touchup_holds_pinned_and_unused_params():
    ndo, elev, ec_obs, _, _ = _synthetic_inputs()
    cfg = _config()
    area = next(p for p in cfg["fit_run"]["outer_params"] if p["key"] == "area_coef")
    area["x0"], area["bounds"] = -1.0, [-1.0, -1.0]
    model = _seed_model()
    model.update(tide_model="dsg", x_station_km=XM, profile_exponent=M,
                 afilt=[0.0] * len(model["afilt"]))
    model_ls, result = touchup_least_squares(cfg, model, elev=elev, ndo=ndo, ec_obs=ec_obs)
    assert model_ls["area_coef"] == -1.0e9
    assert model_ls["g_thr_tide"] == model["g_thr_tide"]
    assert model_ls["tide_model"] == "dsg"
    i_area = _TOUCHUP_OUTER_KEYS.index("area_coef")
    assert not result.free[i_area] and np.all(result.jac[:, i_area] == 0.0)
