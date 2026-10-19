"""Identifiability of the stage taps: SVD of the lagged-stage regressors and the taps' frequency response.

The displacement is xi(t) = sum_k a_k z_T(t + (k0 - k) dt_f) with z_T the 40h high-passed stage.
Its frequency response is H(f) = sum_k a_k exp(i 2 pi f (k0 - k) dt_f): |H| in km per ft of tidal
stage, and arg(H) / (2 pi f) the time by which xi leads the stage (hours).

Writes
  tap_diag_svd.csv        singular values of Z / sqrt(N) on the window (ft rms), their share of
                          sum(s^2), each right singular vector's peak frequency, and per model the
                          tap coordinates c_i = v_i . a and their share of var(xi)
  tap_diag_response.csv   gain and lead at DC (= tap sum), O1, K1, M2, S2 and M4 per model
  tap_diag_response.png   gain and lead vs frequency, over the stage spectrum

Run from example/ with PYTHONPATH including ../src:
  python tap_diagnostics.py --models ssgam_b0.19_k7_mg1 ssgam_b0.19_k7_energy dsg
"""

import argparse

import matplotlib
import numpy as np
import pandas as pd
from scipy.signal import welch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mrzecest.ec_boundary import build_common_features
from mrzecest.fitting_util import read_model_yaml
from mrzecest.ssgam import is_ssgam_yaml, read_ssgam_yaml
from dsg_evaluate import FIT, PAD, SRC
from fitting_example import load_elev_ec
from ndo_chooser import get_ndo

CONSTITUENTS = {"DC": np.inf, "O1": 25.819, "K1": 23.934, "M2": 12.421, "S2": 12.000, "M4": 6.210}


def read_taps(tag):
    """Taps (km per ft, ssgam sign: positive xi upstream) and filter setup of a model."""
    fn = f"model_{SRC}_{tag}.yaml"
    if is_ssgam_yaml(fn):
        m = read_ssgam_yaml(fn)
        return np.asarray(m["afilt"], dtype=float), m["filter_setup"]
    m = read_model_yaml(fn)
    if m["tide_model"] != "dsg":
        raise ValueError(f"{fn}: taps are a displacement (km) only for ssgam and dsg, not {m['tide_model']!r}")
    # dsg taps use the opposite sign (fit_ssgam flips them when seeding)
    return -np.asarray(m["afilt"], dtype=float), m["filter_setup"]


def response(taps, k0, dt_hours, freq_cpd):
    """Complex response at ``freq_cpd`` (cycles per day)."""
    offsets = (k0 - np.arange(taps.size)) * dt_hours
    w = 2.0 * np.pi * np.asarray(freq_cpd, dtype=float)[:, None] / 24.0
    return np.exp(1j * w * offsets[None, :]) @ taps


def lead_hours(h, freq_cpd):
    f = np.asarray(freq_cpd, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(f > 0, np.angle(h) / (2.0 * np.pi * f / 24.0), np.nan)


def peak_frequency(v, k0, dt_hours, grid):
    return float(grid[np.argmax(np.abs(response(v, k0, dt_hours, grid)))])


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--models", nargs="+", required=True, help="model tags: model_<ndo source>_<tag>.yaml")
    p.add_argument("--start", default=str(FIT[0].date()), help="window start (default calibration)")
    p.add_argument("--end", default=str(FIT[1].date()), help="window end")
    p.add_argument("--out", default="tap_diag", help="prefix of the outputs")
    args = p.parse_args()

    taps = {}
    setups = {}
    for tag in args.models:
        taps[tag], setups[tag] = read_taps(tag)
    fs0 = setups[args.models[0]]
    for tag, fs in setups.items():
        if (pd.Timedelta(fs["dt"]), int(fs["k0"]), int(fs["filter_length"])) != \
                (pd.Timedelta(fs0["dt"]), int(fs0["k0"]), int(fs0["filter_length"])):
            raise ValueError(f"filter_setup of {tag} differs from {args.models[0]}: {fs} vs {fs0}")
    k0, dt_h = int(fs0["k0"]), pd.Timedelta(fs0["dt"]).total_seconds() / 3600.0

    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    ndo = get_ndo(SRC, "15min")
    if isinstance(ndo.index, pd.PeriodIndex):
        ndo = ndo.to_timestamp()
    elev, _, _ = load_elev_ec()
    ctx = build_common_features(ndo=ndo.loc[start:end], elev=elev.loc[start - PAD:end + PAD],
                                filter_setup=fs0, pad=PAD, start=start, end=end)
    Z = ctx["Z"].to_numpy(dtype=float)
    _, s, vt = np.linalg.svd(Z / np.sqrt(Z.shape[0]), full_matrices=False)
    grid = np.linspace(0.0, 12.0 / dt_h, 2401)

    svd = pd.DataFrame({"s_ft": s, "s_rel": s / s[0], "share_s2": s**2 / (s**2).sum(),
                        "peak_cpd": [peak_frequency(v, k0, dt_h, grid) for v in vt]},
                       index=pd.RangeIndex(1, s.size + 1, name="i"))
    for tag, a in taps.items():
        c = vt @ a
        svd[f"{tag} c"] = c
        svd[f"{tag} xi_var_share"] = (s * c) ** 2 / ((s * c) ** 2).sum()
    svd.to_csv(f"{args.out}_svd.csv", float_format="%.4g")
    pd.set_option("display.width", 220)
    print(f"Window {start.date()} to {end.date()}, N={Z.shape[0]}, condition number {s[0] / s[-1]:.3g}")
    print(svd.to_string(float_format=lambda v: f"{v:.3g}"))

    f_c = np.array([0.0 if np.isinf(T) else 24.0 / T for T in CONSTITUENTS.values()])
    rows = []
    for tag, a in taps.items():
        h = response(a, k0, dt_h, f_c)
        lead = lead_hours(h, f_c)
        for name, fc, hc, ld in zip(CONSTITUENTS, f_c, h, lead):
            rows.append({"model": tag, "constituent": name, "cpd": fc, "gain_km_per_ft": abs(hc),
                         "lead_h": ld, "re_km_per_ft": hc.real})
    resp = pd.DataFrame(rows)
    resp.to_csv(f"{args.out}_response.csv", index=False, float_format="%.4g")
    print("\nResponse (DC row: re = tap sum):")
    print(resp.pivot(index="model", columns="constituent", values=["gain_km_per_ft", "lead_h"])
          .reindex(columns=list(CONSTITUENTS), level=1).to_string(float_format=lambda v: f"{v:.3g}"))

    f_psd, psd = welch(ctx["elev_tidal"].squeeze().to_numpy(dtype=float), fs=96.0, nperseg=96 * 30)
    fig, ax = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    for i, (tag, a) in enumerate(taps.items()):
        h = response(a, k0, dt_h, grid)
        ax[0].plot(grid, np.abs(h), color=f"C{i}", label=tag)
        ax[1].plot(grid, lead_hours(h, grid), color=f"C{i}")
    for axi in ax:
        for fc in f_c[1:]:
            axi.axvline(fc, color="0.7", lw=0.6, ls=":")
    ax[0].set_ylabel("gain (km / ft)")
    ax[0].legend(fontsize=8)
    ax[1].set_ylabel("xi lead (h)")
    ax[1].set_ylim(-12, 12)
    ax[2].semilogy(f_psd, psd, color="k", lw=0.8)
    ax[2].set_ylabel("tidal stage PSD (ft^2 / cpd)")
    ax[2].set_xlabel("frequency (cpd)")
    ax[2].set_xlim(0, 12.0 / dt_h)
    for axi in ax:
        axi.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{args.out}_response.png", dpi=130)
    print(f"\nwrote {args.out}_svd.csv, {args.out}_response.csv, {args.out}_response.png")


if __name__ == "__main__":
    main()
