# Historical Net Delta Outflow

File ``hypothetical_ndo.csv`` is calculated from a hypothetical scenario and has a daily frequency and units of cfs

# Historical Martinez Salinity

File ``dsm2_mrz_hist_ec.csv`` is from DSM2 and has a frequency of 1 hr and units of uS/cm

# Historical Martinez Elevation

File ``dsm2_mrz_hist_stage.csv`` is from DSM2 and has a frequency of 15 min and units of feet

# Historical NDOI

File ``dsm2_ndo_hist.csv`` is from DSM2 and has a frequency of 15 min and units of cfs

# DSM2 NDOI with and without Suisun Marsh channel depletions

Files ``ndoi_dsm2_with_smcd.csv`` and ``ndoi_dsm2_without_smcd.csv`` are daily DSM2 NDOI in cfs,
1989-12-31 to 2026-07-26, with a ``#`` comment header and columns ``date,value``. The SMCD
version nets out Suisun Marsh channel depletions and is the appropriate input for Martinez.

Known issues, handled in ``example/ndo_chooser.py``:

- 2004-06-03 to 06-06: NDOI down to about -20,000 cfs, consistent with the Upper Jones Tract
  levee failure filling the island. ``rhistinterp`` cannot honor these daily means with its
  -2000 cfs lower bound, so the DSM2 sources start at 2004-06-10.
- 2010-01-03 to 01-10: eight dates missing from both files; filled by linear interpolation
  (``fill_limit = 8`` for the DSM2 sources).