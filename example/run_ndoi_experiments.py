"""Run the NDOI-error experiments on DSM2+SMCD outflow and compare them.

All runs hold AFTERSYM fixed and use DSM2 NDOI net of Suisun Marsh channel
depletions (ndoi_smcd). In order:

  1. shared      infer_summer_ndoi.py        one seasonal shape (zero Apr 1/Dec 1) x a multiplier
                                             per year, May-Oct fitted, --years only
  2. periodic    infer_summer_ndoi.py        periodic seasonal shape x a smoothly varying yearly
                 --periodic                  multiplier, every day fitted, --record-years
  2b groups_w    same, one shape for Sacramento W years and one for all others (C+D+BN+AN),
                 crossed with era (--split-year, default 2013; 0 = no split)
  2c groups_wan  same with W+AN against C+D+BN
  3. spline      infer_ndoi_spline.py        an independent monthly-knot spline per year (--years)
  4. ukf         ndo_correction_example.py   UKF/RTS flow error over the full record
  5. spline_all  infer_ndoi_spline.py        one monthly-knot spline over --record-years, every
                 --mode continuous           day fitted, started from the UKF correction
  6. compare     compare_summer_ndoi.py      all finished methods side by side, --years only

Outputs are <out>_<step>_years.csv / _daily.csv (and each script's own plots),
then <out>_compare.csv / .png / _ec.png. A step whose outputs exist is skipped
unless --force, so the long runs are not repeated when only the comparison
changes.

Run from example/ with PYTHONPATH including ../src:
  python run_ndoi_experiments.py
  python run_ndoi_experiments.py --steps periodic spline_all compare
  python run_ndoi_experiments.py --steps ukf compare --freq 1h --out ndoi_exp_1h
"""

import argparse
import subprocess
import sys
from pathlib import Path

AFTERSYM = "model_ndoi_smcd_ssgam_b0.19_k7_energy.yaml"
YEARS = [2012, 2014, 2015, 2016, 2018, 2020, 2021, 2022]
RECORD_YEARS = (2005, 2024)
METHODS = ("shared", "periodic", "groups_w", "groups_wan", "spline", "ukf", "spline_all")
TYPE_GROUPS = {"groups_w": ["W", "C+D+BN+AN"], "groups_wan": ["W+AN", "C+D+BN"]}
STEPS = METHODS + ("compare",)


def run(cmd):
    print("\n>>> " + " ".join(cmd), flush=True)
    subprocess.run([sys.executable] + cmd, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=AFTERSYM)
    p.add_argument("--years", type=int, nargs="+", default=YEARS,
                   help="years fitted by the shared-shape and per-year spline methods, and compared")
    p.add_argument("--record-years", type=int, nargs=2, default=RECORD_YEARS, metavar=("FIRST", "LAST"),
                   help="consecutive calendar years fitted by the periodic and long-spline methods")
    p.add_argument("--freq", default="15min", choices=["15min", "1h"], help="UKF step")
    p.add_argument("--split-year", type=int, default=2013,
                   help="era split for the grouped steps; 0 for no split")
    p.add_argument("--out", default="ndoi_exp", help="prefix of all outputs")
    p.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    p.add_argument("--force", action="store_true", help="rerun steps whose outputs exist")
    args = p.parse_args()

    years = [str(y) for y in args.years]
    y0, y1 = args.record_years
    record = [str(y) for y in range(y0, y1 + 1)]
    prefixes = {s: f"{args.out}_{s}" for s in METHODS}
    ukf_daily = Path(f"{prefixes['ukf']}_daily.csv")
    split = ["--split-year", str(args.split_year)] if args.split_year else []
    cmds = {
        "shared": ["infer_summer_ndoi.py", "--model", args.model, "--years", *years,
                   "--out", prefixes["shared"]],
        "periodic": ["infer_summer_ndoi.py", "--model", args.model, "--periodic", "--years", *record,
                     "--out", prefixes["periodic"]],
        **{s: ["infer_summer_ndoi.py", "--model", args.model, "--periodic", "--years", *record,
               "--type-groups", *groups, *split, "--out", prefixes[s]] for s, groups in TYPE_GROUPS.items()},
        "spline": ["infer_ndoi_spline.py", "--model", args.model, "--mode", "season", "--years", *years,
                   "--out", prefixes["spline"]],
        "ukf": ["ndo_correction_example.py", "--model", args.model, "--freq", args.freq,
                "--tag", args.out, "--compare-out", prefixes["ukf"]],
        "spline_all": ["infer_ndoi_spline.py", "--model", args.model, "--mode", "continuous",
                       "--opt-start", f"{y0}-01-01", "--opt-end", f"{y1}-12-31", "--out", prefixes["spline_all"]],
    }
    for step in METHODS:
        if step not in args.steps:
            continue
        if Path(f"{prefixes[step]}_years.csv").exists() and not args.force:
            print(f"\n{step}: {prefixes[step]}_years.csv exists, skipped (--force to rerun)")
            continue
        cmd = cmds[step]
        if step == "spline_all":
            if ukf_daily.exists():
                cmd = cmd + ["--init-from", str(ukf_daily)]
            else:
                print(f"\nspline_all: {ukf_daily} not found, starting from zero")
        run(cmd)

    if "compare" in args.steps:
        have = [prefixes[s] for s in METHODS if Path(f"{prefixes[s]}_years.csv").exists()]
        if len(have) < 2:
            raise ValueError(f"need at least two finished methods to compare, have {have}")
        run(["compare_summer_ndoi.py", *have, "--out", f"{args.out}_compare"])


if __name__ == "__main__":
    main()
