"""Simple 15-min look at observed vs modeled Martinez EC over a short window.

Run from example/ with PYTHONPATH including ../src:
  python plot_window.py
  python plot_window.py --start 2021-08-01 --end 2021-09-01 --models ssgam_b0.19_k7_energy
"""

import argparse

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mrzecest.ec_boundary import ec_est_yaml
from fitting_example import load_elev_ec
from ndo_chooser import get_ndo

SRC = "ndoi_smcd"
PAD = pd.Timedelta("9D")
SPINUP = pd.Timedelta("120D")
LABELS = {"pinned": "revised_pinned", "ssgam_b0.19_k7_energy": "AFTERSYM",
          "ssgam_b0.19_k7": "AFTERSYM (no spring-neap)"}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--start", default="2020-08-01")
    p.add_argument("--end", default="2020-09-01")
    p.add_argument("--models", nargs="+", default=["ssgam_b0.19_k7_energy", "pinned"])
    p.add_argument("--out", default=None)
    args = p.parse_args()
    s, e = pd.Timestamp(args.start), pd.Timestamp(args.end)

    ndo = get_ndo(SRC, "15min")
    elev, _, obs15 = load_elev_ec()
    s0 = ndo.loc[s - SPINUP:].index[0]
    e0 = ndo.loc[:e].index[-1]

    fig, (ax, axz, axq) = plt.subplots(3, 1, figsize=(15, 9), sharex=True,
                                       gridspec_kw={"height_ratios": [3, 1, 1]})
    ax.plot(obs15.squeeze().loc[s:e], color="k", lw=0.8, label="observed")
    for i, m in enumerate(args.models):
        est = ec_est_yaml(ndo.loc[s0:e0], elev.loc[s0 - PAD:e0 + PAD], f"model_{SRC}_{m}.yaml")
        ax.plot(est.squeeze().loc[s:e], color=f"C{i}", lw=0.8, label=LABELS.get(m, m))
    ax.set_ylabel("Martinez EC (uS/cm)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    axz.plot(elev.squeeze().loc[s:e], color="C2", lw=0.7)
    axz.set_ylabel("stage (ft)")
    axz.grid(alpha=0.3)
    axq.plot(ndo.squeeze().loc[s:e] / 1e3, color="0.3", lw=0.8)
    axq.set_ylabel("NDOI (kcfs)")
    axq.grid(alpha=0.3)
    fig.suptitle(f"Martinez EC {s:%Y-%m-%d} to {e:%Y-%m-%d}")
    fig.tight_layout()
    out = args.out or f"window_{s:%Y%m%d}_{e:%Y%m%d}.png"
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
