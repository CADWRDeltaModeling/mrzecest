"""Interactive HTML comparing daily NDO from each source, with differences from Dayflow."""

import argparse
from pathlib import Path

import pandas as pd
from bokeh.io import output_file, save
from bokeh.layouts import column
from bokeh.models import RangeTool
from bokeh.plotting import figure

from ndo_chooser import get_ndo, NDO_SOURCES

COLORS = {"dayflow": "firebrick", "dsm2": "seagreen", "ndoi_smcd": "steelblue"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sources", nargs="+", default=["dayflow", "ndoi_smcd"], choices=NDO_SOURCES)
    parser.add_argument("--out", default="ndo_compare/ndo_series.html")
    args = parser.parse_args()

    # get_ndo applies the same masking/filling the fits see; daily mean recovers the daily values.
    daily = pd.DataFrame({s: get_ndo(s, "15min").resample("D").mean() for s in args.sources})
    start, end = daily.dropna(how="all").index[[0, -1]]

    tools = "xpan,xwheel_zoom,box_zoom,reset,save,hover"
    p = figure(height=380, width=1400, x_axis_type="datetime", x_range=(start, end), tools=tools,
               active_scroll="xwheel_zoom", title="Net Delta Outflow by source (daily)")
    for s in daily:
        p.line(daily.index, daily[s].values, color=COLORS[s], line_width=1.2, legend_label=s)
    p.yaxis.axis_label = "NDO (cfs)"
    p.legend.click_policy = "hide"
    p.legend.location = "top_left"

    panels = [p]
    if "dayflow" in daily and len(daily.columns) > 1:
        d = figure(height=250, width=1400, x_axis_type="datetime", x_range=p.x_range, tools=tools,
                   active_scroll="xwheel_zoom", title="Difference from Dayflow (daily)")
        for s in daily.columns.drop("dayflow"):
            d.line(daily.index, (daily[s] - daily["dayflow"]).values, color=COLORS[s],
                   line_width=1.0, legend_label=f"{s} - dayflow")
        d.line([start, end], [0, 0], color="black", line_width=0.5)
        d.yaxis.axis_label = "cfs"
        d.legend.click_policy = "hide"
        d.legend.location = "top_left"
        panels.append(d)

    select = figure(height=130, width=1400, x_axis_type="datetime", y_axis_type=None, tools="",
                    toolbar_location=None, title="Drag or resize the box to choose the window")
    for s in daily:
        select.line(daily.index, daily[s].values, color=COLORS[s], line_width=1)
    rt = RangeTool(x_range=p.x_range)
    rt.overlay.fill_alpha = 0.2
    select.add_tools(rt)
    panels.append(select)

    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    output_file(out, title="NDO by source", mode="inline")
    save(column(*panels))
    print(f"Wrote {out.resolve()}")


if __name__ == "__main__":
    main()
