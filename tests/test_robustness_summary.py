import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "example" / "robustness"))

import summarize_perturbations as sp  # noqa: E402


def _daily(dq_by_year, ndoi=5000.0):
    idx = pd.date_range("2005-01-01", "2024-12-31", freq="D")
    dq = pd.Series(idx.year.map(dq_by_year).to_numpy(dtype=float), index=idx)
    return pd.DataFrame({"ndoi": ndoi, "dq": dq, "ndoi_corrected": ndoi + dq}, index=idx)


def test_season_means_and_coverage():
    daily = _daily(lambda y: 100.0 * (y - 2004))
    daily.loc["2010-06-01":"2010-07-31", "dq"] = np.nan
    t = sp.season_means(daily, [2009, 2010, 2011]).set_index(["season", "year"])
    assert t.loc[("Jun-Jul", 2009), "dq"] == 500.0
    assert np.isnan(t.loc[("Jun-Jul", 2010), "dq"])
    assert t.loc[("Aug-Oct", 2010), "ndoi_corrected"] == 5600.0


def test_era_break_by_group():
    years = list(range(2005, 2025))
    daily = _daily(lambda y: 1000.0 if y < 2013 else 100.0)
    table = sp.season_means(daily, years).assign(run="base", method="ukf")
    types = pd.DataFrame({"sac_type": ["W" if y % 2 else "D" for y in years]}, index=pd.Index(years, name="wy"))
    brk = sp.era_break(table, sp.year_group(years, types))
    assert set(brk["group"]) == {"C/D/BN", "W/AN"}
    np.testing.assert_allclose(brk["break_dq"], -900.0)


def test_coherence_detects_agreement_and_offset():
    years = list(range(2005, 2025))
    rng = np.random.default_rng(1)
    base = dict(zip(years, rng.normal(0, 500, len(years))))
    runs = {"base": _daily(base), "shifted": _daily({y: v + 300.0 for y, v in base.items()}),
            "flipped": _daily({y: -v for y, v in base.items()})}
    table = pd.concat([sp.season_means(d, years).assign(run=r, method="ukf") for r, d in runs.items()])
    coh = sp.coherence(table).set_index(["run", "season"])
    assert coh.loc[("shifted", "Jun-Jul"), "r_dq"] > 0.999
    assert abs(coh.loc[("shifted", "Jun-Jul"), "rmsd_ndoi_corrected"] - 300.0) < 1e-6
    assert coh.loc[("flipped", "Jun-Jul"), "r_dq"] < -0.999
