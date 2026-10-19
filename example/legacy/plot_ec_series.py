"""Interactive HTML of observed Martinez EC with estimates driven by each NDO source over the full record.

Each source uses its own fitted model, model_<source>[_<tag>].yaml.
"""

import argparse
from pathlib import Path

import pandas as pd
from bokeh.io import output_file, save
from bokeh.layouts import column
from bokeh.models import RangeTool
from bokeh.plotting import figure

from mrzecest.ec_boundary import ec_est_yaml
from fitting_example import load_elev_ec
from ndo_chooser import get_ndo, NDO_SOURCES

PAD = pd.Timedelta("9d")
SPINUP = pd.Timedelta("60d")
COLORS = {"obs": "black", "dayflow": "firebrick", "dsm2": "seagreen", "ndoi_smcd": "steelblue"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sources", nargs="+", default=["dayflow", "ndoi_smcd"], choices=NDO_SOURCES)
    parser.add_argument("--tag", default="", help="model variant suffix, e.g. 'wide'")
    parser.add_argument("--freq", default="1h", help="plot sampling; '15min' keeps every point but makes a large file")
    parser.add_argument("--out", default="ndo_compare/ec_series.html")
    args = parser.parse_args()

    elev, _, obs15 = load_elev_ec()
    obs = obs15.squeeze()
    ndos = {s: get_ndo(s, "15min") for s in args.sources}
    start = max(n.first_valid_index() for n in ndos.values()) + SPINUP
    end = min(n.last_valid_index() for n in ndos.values())

    series = {"obs": obs.loc[start:end]}
    color = {"obs": COLORS["obs"]}
    for src, ndo in ndos.items():
        name = f"{src}_{args.tag}" if args.tag else src
        est = ec_est_yaml(ndo.loc[start - SPINUP:end], elev.loc[start - SPINUP - PAD:end + PAD], f"model_{name}.yaml")
        series[name] = est.squeeze().loc[start:end]
        color[name] = COLORS[src]
        print(f"{name}: {series[name].index[0]} .. {series[name].index[-1]}")
    series = {k: s.asfreq(args.freq) for k, s in series.items()}

    p = figure(height=450, width=1400, x_axis_type="datetime", x_range=(start, end), y_range=(0, 45000),
               tools="xpan,xwheel_zoom,box_zoom,reset,save,hover", active_scroll="xwheel_zoom",
               output_backend="webgl", title="Martinez EC: observed and estimates by NDO source")
    for name, s in series.items():
        p.line(s.index, s.values, line_width=1.2 if name == "obs" else 1.0,
               color=color[name], alpha=0.9, legend_label=name)
    p.yaxis.axis_label = "EC (uS/cm)"
    p.legend.click_policy = "hide"
    p.legend.location = "top_left"

    daily = {k: s.resample("D").mean() for k, s in series.items()}
    select = figure(height=150, width=1400, x_axis_type="datetime", y_range=p.y_range, y_axis_type=None,
                    tools="", toolbar_location=None, output_backend="webgl",
                    title="Drag or resize the box to choose the window (daily means)")
    for name, s in daily.items():
        select.line(s.index, s.values, color=color[name], line_width=1)
    rt = RangeTool(x_range=p.x_range)
    rt.overlay.fill_alpha = 0.2
    select.add_tools(rt)

    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    output_file(out, title="Martinez EC by NDO source", mode="inline")
    save(column(p, select))
    print(f"Wrote {out.resolve()}")


if __name__ == "__main__":
    main()
