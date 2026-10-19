import pandas as pd
from vtools import rhistinterp
from dms_datastore.read_ts import read_ts
import matplotlib.pyplot as plt

import numpy as np

NDO_SOURCES = ("dayflow", "dsm2", "ndoi_smcd")


def get_ndo(ndo_source: str, freq) -> pd.Series:
    """Obtain example ndo source from various locations, including Dayflow or DSM2."""
    fill_limit = 4
    if ndo_source in ("dsm2", "ndoi_smcd"):
        fn = "ndoi_dsm2_without_smcd.csv" if ndo_source == "dsm2" else "ndoi_dsm2_with_smcd.csv"
        ndo = pd.read_csv(
            f"./data/{fn}",
            header=0, index_col=0, parse_dates=["date"], comment="#"
        ).squeeze()
        # Starts after the June 2004 Jones Tract breach; fill_limit spans the 2010-01-03..10 gap in the files.
        ndo = ndo.loc["2004-06-10":]
        fill_limit = 8
    elif ndo_source == "dayflow":
        ndo2 = read_ts(
            "//cnrastore-bdo/Modeling_Data/dayflow/dayflow_ndoi_flow_2000_9999.csv"
        ).loc["2000":"2025-09-20",:]
        ndo = ndo2.squeeze()
    else:
        raise ValueError(f"Unknown ndo_source {ndo_source!r}; expected one of {NDO_SOURCES}")

    ndo = ndo.asfreq("d")
    ndo.loc[ndo < -2000.0] = np.nan
    ndo = ndo.interpolate(limit=fill_limit)
    ndo = ndo.to_period("d")
    ndo15 = rhistinterp(ndo, freq, lowbound=-2000.0)
    ndo15 = ndo15.asfreq(freq)
    return ndo15


def main():
    ndo_dsm = get_ndo("dayflow", "15min")
    ndo_dayflow = get_ndo("dsm2", "15min")
    if ndo_dsm is None or ndo_dayflow is None:
        raise ValueError("Expected NDO series.")

    fig, ax = plt.subplots()
    idx_dsm = (
        ndo_dsm.index.to_timestamp()
        if isinstance(ndo_dsm.index, pd.PeriodIndex)
        else ndo_dsm.index
    )
    idx_dayflow = (
        ndo_dayflow.index.to_timestamp()
        if isinstance(ndo_dayflow.index, pd.PeriodIndex)
        else ndo_dayflow.index
    )
    ax.plot(idx_dsm, ndo_dsm.values, label="Dayflow")
    ax.plot(idx_dayflow, ndo_dayflow.values, label="DSM2")
    ax.set_xlabel("Datetime")
    ax.set_ylabel("Net Delta Outflow")
    ax.legend()
    fig.autofmt_xdate()
    plt.show()


if __name__ == "__main__":
    main()
