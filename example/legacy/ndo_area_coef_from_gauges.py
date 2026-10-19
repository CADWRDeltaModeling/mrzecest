"""Estimate the area_coef that best reconciles daily NDO with gauged western-Delta outflow.

Gauged outflow is the sum of tidally filtered (cosine_lanczos 40h) flows at
Rio Vista (srv), Threemile Slough (tsl), Jersey Point (sjw) and Dutch Slough (dsj).
It contains the spring-neap filling/draining "wiggles" that daily mass-balance
NDO (DSM2, Dayflow) lacks. We fit

    Q_gauge = NDO + c + area_coef * d(elev_filt)/dt

with elev_filt the 40h-filtered Martinez stage (ft) and d/dt in ft/s, i.e. the
same feature and units as mrzecest.ec_boundary.ndo_mod (area_coef in ft^2).

Run from the example directory (ndo_chooser uses ./data paths).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import signal
from vtools import cosine_lanczos
from dms_datastore import read_ts_repo

from ndo_chooser import get_ndo

STATIONS = ["srv", "tsl", "sjw", "dsj"]
FREQ = "15min"
STEPS_PER_DAY = 96
INTERP_LIMIT = 8  # 2 h of 15-min steps
FILTER = "40h"
HIGHPASS_WINDOW = 31  # days; removes seasonal gauge-vs-NDO bias, keeps spring-neap band
SHORT_HIGHPASS_WINDOW = 9  # days; passes mostly periods < ~10 d (half power near spring-neap)
NPERSEG = 128  # days per Welch segment
BANDS_D = [(3, 7), (7, 20), (20, 40)]  # period bands, days
SPRING_NEAP_D = 14.77


def _read_flow(station):
    ts = read_ts_repo(station, "flow", repo="screened", force_regular=True)
    if ts is None:
        raise ValueError(f"No screened flow files for station {station}")
    return ts.squeeze("columns").resample(FREQ).interpolate(limit=INTERP_LIMIT)


def gauged_outflow():
    """Sum of subtidal flows over STATIONS on a 15-min index (NaN where any station is missing)."""
    parts = []
    for st in STATIONS:
        s = _read_flow(st)
        print(f"{st:>4s} flow: {s.first_valid_index()} .. {s.last_valid_index()}  mean={s.mean():9.0f} cfs")
        parts.append(cosine_lanczos(s, FILTER).rename(st))
    df = pd.concat(parts, axis=1, sort=True)
    return df.sum(axis=1, min_count=len(parts))


def d_elev_filt():
    """Central-difference d/dt (ft/s) of 40h-filtered Martinez stage, as in build_common_features."""
    elev = pd.read_csv(
        "./data/dms_mrz_elev_filled.csv", header=0, index_col=0, parse_dates=["datetime"]
    ).squeeze("columns").asfreq(FREQ)
    ef = cosine_lanczos(elev, FILTER)
    dt2 = 2.0 * pd.Timedelta(FREQ).total_seconds()
    return (ef.shift(-1) - ef.shift(1)) / dt2


def daily_mean(ts):
    if isinstance(ts.index, pd.PeriodIndex):
        ts = ts.to_timestamp()
    r = ts.resample("D")
    return r.mean().where(r.count() == STEPS_PER_DAY)


def highpass(ts, window=HIGHPASS_WINDOW):
    return ts - ts.rolling(window, center=True, min_periods=window).mean()


def case_frame(q, ndo, x):
    """Daily Q, NDO, d(elev)/dt, residual Q-NDO and high-passed residual/regressor on a gap-preserving daily index."""
    df = pd.concat([q.rename("q"), ndo.rename("ndo"), x.rename("delev")], axis=1, sort=True).asfreq("D")
    df["resid"] = df.q - df.ndo
    df["resid_hp"] = highpass(df.resid)
    df["delev_hp"] = highpass(df.delev)
    df["resid_hps"] = highpass(df.resid, SHORT_HIGHPASS_WINDOW)
    df["delev_hps"] = highpass(df.delev, SHORT_HIGHPASS_WINDOW)
    return df


def fit(y, x, intercept, robust=False):
    """Regress y on x; returns slope, its standard error and centered R^2 = 1 - var(misfit)/var(y)."""
    X = sm.add_constant(x) if intercept else x.to_frame()
    res = (sm.RLM(y, X, M=sm.robust.norms.HuberT()) if robust else sm.OLS(y, X)).fit()
    r2 = 1.0 - np.var(y - res.fittedvalues) / np.var(y)
    return res.params[x.name], res.bse[x.name], r2


def longest_run(df):
    ok = df.notna().all(axis=1)
    run_id = (ok != ok.shift()).cumsum()[ok]
    return df[ok][run_id == run_id.value_counts().idxmax()]


def transfer(df):
    """Welch cross-spectrum from -d(elev)/dt to Q-NDO over the longest gap-free run.

    Gain is in ft^2 (comparable to -area_coef); phase > 0 means the residual leads.
    """
    seg = longest_run(df[["resid", "delev"]])
    if len(seg) < 2 * NPERSEG:
        return None, len(seg)
    x = -seg.delev.to_numpy()
    y = seg.resid.to_numpy()
    kw = dict(fs=1.0, nperseg=NPERSEG, detrend="linear")
    f, pxy = signal.csd(x, y, **kw)
    _, pxx = signal.welch(x, **kw)
    _, coh = signal.coherence(x, y, **kw)
    sp = pd.DataFrame({"pxy": pxy, "pxx": pxx, "coherence": coh}, index=pd.Index(f, name="cpd")).iloc[1:]
    sp["period_d"] = 1.0 / sp.index
    h = sp.pxy / sp.pxx
    sp["gain_ft2"] = np.abs(h)
    sp["phase_deg"] = np.degrees(np.angle(h))
    return sp, len(seg)


def band_summary(case, sp):
    rows = []
    for lo, hi in BANDS_D:
        b = sp[(sp.period_d >= lo) & (sp.period_d < hi)]
        h = b.pxy.sum() / b.pxx.sum()
        phase = np.degrees(np.angle(h))
        # > 0 means flow responds after the stage signal.
        lag_h = -phase / 360.0 * np.sqrt(lo * hi) * 24.0
        rows.append((case, f"{lo}-{hi}d", b.coherence.mean(), abs(h), phase, lag_h))
    return rows


def plot_timeseries(panels, fname):
    fig, axes = plt.subplots(len(panels), 1, figsize=(14, 2.6 * len(panels)), squeeze=False)
    for ax, (case, df, a, r2) in zip(axes[:, 0], panels):
        ax.plot(df.index, df.resid_hp, color="k", lw=0.8, label="Q - NDO, highpassed")
        ax.plot(df.index, a * df.delev_hp, color="firebrick", lw=0.8,
                label=f"area_coef * d(elev)/dt, area_coef={a:.3g} ft$^2$")
        ax.axhline(0, color="0.7", lw=0.5)
        ax.set_title(f"{case}   R$^2$={r2:.2f}", fontsize=10)
        ax.set_ylabel("cfs")
        ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    print(f"wrote {fname}")


def plot_diagnostics(spectra, fname):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    ax_coh, ax_gain, ax_phase = axes
    for case, sp in spectra.items():
        b = sp[(sp.period_d >= BANDS_D[0][0]) & (sp.period_d <= BANDS_D[-1][1])]
        ax_coh.semilogx(b.period_d, b.coherence, label=case)
        ax_gain.semilogx(b.period_d, b.gain_ft2, label=case)
        ax_phase.semilogx(b.period_d, b.phase_deg, label=case)
    for ax in (ax_coh, ax_gain, ax_phase):
        ax.axvline(SPRING_NEAP_D, color="0.6", ls="--", lw=0.8)
        ax.set_xlabel("period (days)")
        ax.legend(fontsize=7)
    ax_coh.set_ylabel("squared coherence")
    ax_gain.set_ylabel("gain = effective -area_coef (ft$^2$)")
    ax_phase.set_ylabel("phase (deg, >0: residual leads)")
    ax_phase.axhline(0, color="0.7", lw=0.5)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    print(f"wrote {fname}")


def fit_and_report(flows, pairs, x15, tag, min_wy_days=200):
    """Fit area_coef for each (flow label, NDO source) pair, print tables and write diagnostic plots.

    Parameters
    ----------
    flows : dict
        Label -> daily subtidal flow (cfs).
    pairs : list of tuple
        (flow label, NDO source understood by ``get_ndo``) combinations to fit.
    x15 : pandas.Series
        15-min d(elev_filt)/dt (ft/s) from ``d_elev_filt``.
    tag : str
        Prefix for output figure names.
    min_wy_days : int
        Minimum high-passed days for a water-year estimate.
    """
    x = daily_mean(x15)
    ndos = {src: daily_mean(get_ndo(src, FREQ)) for src in dict.fromkeys(s for _, s in pairs)}
    rows, wy_rows, band_rows, panels = [], [], [], []
    spectra = {}
    for label, src in pairs:
        case = f"{label}/{src}"
        df = case_frame(flows[label], ndos[src], x)
        raw = df[["resid", "delev"]].dropna()
        hp = df[["resid_hp", "delev_hp"]].dropna()
        hps = df[["resid_hps", "delev_hps"]].dropna()
        print(f"\n[{case}] {len(raw)} days {raw.index[0].date()} .. {raw.index[-1].date()}  "
              f"mean(Q - NDO) = {raw.resid.mean():.0f} cfs")

        a, se, r2 = fit(raw.resid, raw.delev, intercept=True)
        rows.append((label, src, "raw OLS + const", a, se, r2, len(raw)))
        a, se, r2 = fit(hps.resid_hps, hps.delev_hps, intercept=False)
        rows.append((label, src, f"highpass {SHORT_HIGHPASS_WINDOW}d OLS", a, se, r2, len(hps)))
        a, se, r2 = fit(hps.resid_hps, hps.delev_hps, intercept=False, robust=True)
        rows.append((label, src, f"highpass {SHORT_HIGHPASS_WINDOW}d Huber", a, se, r2, len(hps)))
        a, se, r2 = fit(hp.resid_hp, hp.delev_hp, intercept=False)
        rows.append((label, src, f"highpass {HIGHPASS_WINDOW}d OLS", a, se, r2, len(hp)))
        a, se, r2 = fit(hp.resid_hp, hp.delev_hp, intercept=False, robust=True)
        rows.append((label, src, f"highpass {HIGHPASS_WINDOW}d Huber", a, se, r2, len(hp)))
        panels.append((case, df.loc[hp.index[0]:hp.index[-1]], a, r2))

        wy = hp.index.year + (hp.index.month >= 10)
        for year, g in hp.groupby(wy):
            if len(g) >= min_wy_days:
                wy_rows.append((case, year, fit(g.resid_hp, g.delev_hp, intercept=False, robust=True)[0]))

        sp, nrun = transfer(df)
        if sp is None:
            print(f"[{case}] longest gap-free run {nrun} d < {2 * NPERSEG} d; no spectral estimate")
        else:
            spectra[case] = sp
            band_rows.extend(band_summary(f"{case} ({nrun} d)", sp))

    pd.set_option("display.width", 160)
    fmt = lambda v: f"{v:.4g}"
    out = pd.DataFrame(rows, columns=["flow", "ndo", "method", "area_coef_ft2", "se_ft2", "r2", "n"])
    print("\n", out.to_string(index=False, float_format=fmt))
    if wy_rows:
        wy = pd.DataFrame(wy_rows, columns=["case", "wy", "area_coef_ft2"])
        print("\nHuber highpass area_coef by water year:")
        print(wy.pivot(index="wy", columns="case", values="area_coef_ft2").to_string(float_format=lambda v: f"{v:.3g}"))
    if band_rows:
        bands = pd.DataFrame(band_rows, columns=["case", "band", "coh2", "gain_ft2", "phase_deg", "lag_h"])
        print("\nCross-spectral band summary (gain ~ -area_coef; lag_h > 0: flow responds after stage):")
        print(bands.to_string(index=False, float_format=fmt))

    plot_timeseries(panels, f"area_coef_{tag}_timeseries.png")
    plot_diagnostics(spectra, f"area_coef_{tag}_diagnostics.png")
    plt.show()


def main():
    q = daily_mean(gauged_outflow())
    fit_and_report({"gauges": q}, [("gauges", "dsm2"), ("gauges", "dayflow")], d_elev_filt(), tag="gauges")


if __name__ == "__main__":
    main()
