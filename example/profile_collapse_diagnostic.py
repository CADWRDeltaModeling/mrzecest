"""Model-free estimate of b per station pair from the collapse of daily EC onto one profile.

Uses daily-mean EC at Martinez and other stations and the AFTERSYM antecedent flow
G_e = G (E/E_ref)**-kappa (no profile fit). Under one self-similar profile, EC depends only
on v = ln x - b ln G_e. For each b in the grid, daily EC is binned on v and the RMS
difference (uS/cm) between each station's bin means and Martinez's is reported; its minimum
over b estimates b for that pair.

Writes <out>_collapse.csv and <out>_collapse.png.

Run from example/ with PYTHONPATH including ../src:
  python profile_collapse_diagnostic.py
  python profile_collapse_diagnostic.py --station carqb@upper=45 --station mal@upper=75 --window all
"""

import argparse

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mrzecest.ssgam import ec_est_ssgam, read_ssgam_yaml
from dsg_evaluate import FIT, HELDOUT, PAD, SPINUP
from fit_ssgam_multi import VALID, parse_station, read_station_ec
from fitting_example import load_elev_ec
from ndo_chooser import get_ndo

WINDOWS = {"cal": FIT, "withheld": HELDOUT, "all": (HELDOUT[0], FIT[1])}


def effective_g(ndo, elev, model, start, end):
    """15-min G_e = G (E/E_ref)**-kappa from the model's flow chain."""
    s0 = max(ndo.first_valid_index(), start - SPINUP)
    _, comp = ec_est_ssgam(ndo.loc[s0:end], elev.loc[s0 - PAD:end + PAD], model, return_components=True)
    kappa = float(model.get("energy_g_exponent", 0.0))
    ge = comp["g"] * (comp["energy"] / float(model.get("energy_ref", 1.0))) ** -kappa
    return ge.loc[start:end]


def collapse_table(daily, xs, ref, b_grid, gstar, bin_width, min_days=3):
    """RMS (uS/cm) of station-minus-reference bin means on v, per station and b."""
    rows = []
    for b in b_grid:
        v = {s: np.log(x / xs[ref]) - b * np.log(daily["ge"] / gstar) for s, x in xs.items()}
        bins = {s: np.floor(v[s] / bin_width) for s in xs}
        ref_g = daily[ref].groupby(bins[ref])
        ref_means = ref_g.mean()[ref_g.count() >= min_days]
        for s in xs:
            if s == ref:
                continue
            g = daily[s].groupby(bins[s])
            n = g.count()
            m = g.mean()[n >= min_days]
            diff = (m - ref_means.reindex(m.index)).dropna()
            w = n.reindex(diff.index)
            rows.append({"station": s, "b": b, "bins": len(diff), "days": int(w.sum()),
                         "rms": float(np.sqrt(np.average(diff**2, weights=w))) if len(diff) else np.nan})
    return pd.DataFrame(rows)


def plot_collapse(daily, xs, ref, b_show, gstar, fname):
    fig, axes = plt.subplots(1, len(b_show), figsize=(5 * len(b_show), 4), squeeze=False, sharey=True)
    for ax, b in zip(axes[0], b_show):
        for i, (s, x) in enumerate(xs.items()):
            r = (x / xs[ref]) * (daily["ge"] / gstar) ** -b
            ax.plot(r, daily[s], ".", ms=2, alpha=0.3, color=f"C{i}", label=s)
        ax.set_yscale("log")
        ax.set_title(f"b = {b:g}")
        ax.set_xlabel("r (1 at the Martinez anchor flow)")
        ax.grid(alpha=0.3, which="both")
    axes[0, 0].set_ylabel("daily EC (uS/cm)")
    axes[0, 0].legend(markerscale=5)
    fig.tight_layout()
    fig.savefig(fname, dpi=120)
    print(f"wrote {fname}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="model_ndoi_smcd_ssgam_b0.19_k7_energy.yaml",
                   help="single-station AFTERSYM model at Martinez (supplies G_e and the anchor flow)")
    p.add_argument("--ndo-source", default="ndoi_smcd")
    p.add_argument("--station", action="append", default=None,
                   help="repeatable: 'id[@subloc]=km'; default carqb@upper=45 and mal@upper=75")
    p.add_argument("--repo", default="screened")
    p.add_argument("--window", choices=tuple(WINDOWS), default="cal")
    p.add_argument("--b-grid", type=float, nargs="+",
                   default=[-0.11, -0.14, -0.16, -0.18, -0.19, -0.20, -0.22, -0.25, -0.28, -0.32])
    p.add_argument("--b-show", type=float, nargs="+", default=[-0.11, -0.19, -0.25])
    p.add_argument("--bin-width", type=float, default=0.02, help="bin width in v = ln r")
    p.add_argument("--out", default="profile_collapse")
    args = p.parse_args()

    model = read_ssgam_yaml(args.model)
    others = [parse_station(s, np.nan) for s in (args.station or ["carqb@upper=45", "mal@upper=75"])]
    if any(np.isnan(km) for _, _, km in others):
        raise ValueError("every --station needs '=km'")
    start, end = WINDOWS[args.window]

    ndo = get_ndo(args.ndo_source, "15min")
    if isinstance(ndo.index, pd.PeriodIndex):
        ndo = ndo.to_timestamp()
    elev, _, mrz15 = load_elev_ec()
    end = min(end, ndo.last_valid_index(), elev.last_valid_index() - PAD)
    ge = effective_g(ndo.loc[VALID[0]:VALID[1]], elev, model, start, end)

    xs = {"mrz": float(model["x_station_km"]), **{n: km for _, n, km in others}}
    ec15 = {"mrz": mrz15.squeeze()}
    ec15.update({n: read_station_ec(sid, args.repo) for sid, n, _ in others})
    daily = pd.DataFrame({s: o.loc[start:end].resample("D").mean() for s, o in ec15.items()})
    daily["ge"] = ge.resample("D").mean()
    daily = daily.dropna(subset=["ge"])

    b, c, gref = float(model["x2_exponent"]), float(model["x2_scale_km"]), float(model["g_ref"])
    gstar = gref * (xs["mrz"] / c) ** (1.0 / b)
    print(f"window {start.date()}..{end.date()}, {len(daily)} days; Martinez anchor flow {gstar:.0f} cfs")

    ct = collapse_table(daily, xs, "mrz", args.b_grid, gstar, args.bin_width)
    ct.to_csv(f"{args.out}_collapse.csv", index=False, float_format="%.4g")
    print("\nCollapse: RMS of station minus Martinez bin means (uS/cm):")
    print(ct.pivot(index="b", columns="station", values="rms").to_string(float_format=lambda v: f"{v:.0f}"))
    for s, g in ct.groupby("station"):
        best = g.loc[g["rms"].idxmin()]
        print(f"{s}: best b = {best['b']:g} (rms {best['rms']:.0f}, {int(best['bins'])} bins)")

    plot_collapse(daily, xs, "mrz", args.b_show, gstar, f"{args.out}_collapse.png")


if __name__ == "__main__":
    main()
