"""Run the NDOI-error robustness matrix: UKF flow error and long spline under perturbed inputs.

Each run changes one thing relative to the base run (AFTERSYM, DSM2+SMCD NDOI, calibrated
2015-05-05..2025-09-01), whose outputs are ``example/ndoi_exp_ukf_*`` and
``example/ndoi_exp_spline_all_*`` from run_ndoi_experiments.py and are not rerun:

  1a_dsm2, 1a_dayflow     other NDOI, AFTERSYM held at its DSM2+SMCD fit
  1b_dsm2, 1b_dayflow     other NDOI, AFTERSYM refitted to it
  2a_pinned               revised_pinned EC model (spline only)
  2b_dsg                  DSG EC model (spline only)
  2c_k7                   AFTERSYM without the spring-neap terms
  3_early                 AFTERSYM refitted to 2004-08-09..2015-05-04

Steps per run: fit (refits only), ukf, spline. The spline starts from the same run's UKF
correction when there is one. A step whose output exists is skipped unless --force. All
outputs go under robustness/ as <run>_ukf_daily.csv, <run>_spline_daily.csv (and _years.csv),
refitted models under robustness/models/. Summarize with summarize_perturbations.py.

The scripts called here expect example/ as the working directory, so this driver runs them
there, in the active environment (mrzecest must be installed). Run from anywhere:
  python robustness/run_perturbations.py --list
  python robustness/run_perturbations.py --only 2c_k7 --dry-run
  python robustness/run_perturbations.py --only 1a_dsm2 2b_dsg --steps spline
"""

import argparse
import subprocess
import sys
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parent.parent
OUT = "robustness"
AFTERSYM = "model_ndoi_smcd_ssgam_b0.19_k7_energy.yaml"
RECORD_YEARS = (2005, 2024)
EARLY_WINDOW = ("2004-08-09", "2015-05-04")
STEPS = ("fit", "ukf", "spline")

# model None: refit to this run's NDOI (and window); methods: which of ukf/spline run
RUNS = {
    "1a_dsm2": dict(ndo="dsm2", model=AFTERSYM, methods=("ukf", "spline")),
    "1a_dayflow": dict(ndo="dayflow", model=AFTERSYM, methods=("ukf", "spline")),
    "1b_dsm2": dict(ndo="dsm2", model=None, methods=("ukf", "spline")),
    "1b_dayflow": dict(ndo="dayflow", model=None, methods=("ukf", "spline")),
    "2a_pinned": dict(ndo="ndoi_smcd", model="model_ndoi_smcd_pinned.yaml", methods=("spline",)),
    "2b_dsg": dict(ndo="ndoi_smcd", model="model_ndoi_smcd_dsg.yaml", methods=("spline",)),
    "2c_k7": dict(ndo="ndoi_smcd", model="model_ndoi_smcd_ssgam_b0.19_k7.yaml", methods=("ukf", "spline")),
    "3_early": dict(ndo="ndoi_smcd", model=None, fit_window=EARLY_WINDOW, methods=("ukf", "spline")),
}


def fit_model_path(run):
    return f"{OUT}/models/model_{run}.yaml"


def prefix(run, method):
    return f"{OUT}/{run}_{method}"


def build_commands(run, spec, freq, error_abs, error_rel):
    """Commands (relative to example/) for each step of one run, keyed by step."""
    y0, y1 = RECORD_YEARS
    model = spec["model"] or fit_model_path(run)
    cmds = {}
    if spec["model"] is None:
        fit = ["fit_ssgam.py", "--seed", AFTERSYM, "--ndo-source", spec["ndo"], "--energy", "both",
               "--x2-exponent", "-0.19", "--n-basis", "7", "--tag", run, "--out", model]
        if "fit_window" in spec:
            fit += ["--fit-start", spec["fit_window"][0], "--fit-end", spec["fit_window"][1]]
        cmds["fit"] = fit
    if "ukf" in spec["methods"]:
        cmds["ukf"] = ["ndo_correction_example.py", "--model", model, "--ndo-source", spec["ndo"],
                       "--freq", freq, "--tag", run, "--outdir", f"{OUT}/ukf_plots",
                       "--error-abs", str(error_abs), "--error-rel", str(error_rel),
                       "--compare-out", prefix(run, "ukf")]
    cmds["spline"] = ["infer_ndoi_spline.py", "--model", model, "--ndo-source", spec["ndo"],
                      "--mode", "continuous", "--opt-start", f"{y0}-01-01", "--opt-end", f"{y1}-12-31",
                      "--out", prefix(run, "spline")]
    return cmds


def output_of(run, step):
    return {"fit": fit_model_path(run), "ukf": f"{prefix(run, 'ukf')}_daily.csv",
            "spline": f"{prefix(run, 'spline')}_daily.csv"}[step]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--only", nargs="+", choices=list(RUNS), default=list(RUNS), help="runs to do")
    p.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    p.add_argument("--freq", default="15min", choices=["15min", "1h"], help="UKF step")
    p.add_argument("--error-abs", type=float, default=500.0, help="UKF absolute EC error (uS/cm)")
    p.add_argument("--error-rel", type=float, default=0.5, help="UKF relative error on EC - sb")
    p.add_argument("--force", action="store_true", help="rerun steps whose outputs exist")
    p.add_argument("--dry-run", action="store_true", help="print the commands only")
    p.add_argument("--list", action="store_true", help="list runs and exit")
    args = p.parse_args()

    if args.list:
        for run, spec in RUNS.items():
            print(f"{run:12s} ndo={spec['ndo']:10s} model={spec['model'] or 'refit':45s} {'+'.join(spec['methods'])}")
        return

    (EXAMPLE / OUT / "models").mkdir(parents=True, exist_ok=True)
    (EXAMPLE / OUT / "ukf_plots").mkdir(parents=True, exist_ok=True)
    for run in args.only:
        cmds = build_commands(run, RUNS[run], args.freq, args.error_abs, args.error_rel)
        for step in args.steps:
            if step not in cmds:
                continue
            out = output_of(run, step)
            if (EXAMPLE / out).exists() and not args.force:
                print(f"\n{run} {step}: {out} exists, skipped (--force to rerun)")
                continue
            cmd = cmds[step]
            if step == "spline" and "ukf" in cmds and (EXAMPLE / output_of(run, "ukf")).exists():
                cmd = cmd + ["--init-from", output_of(run, "ukf")]
            print(f"\n>>> [{run} {step}] " + " ".join(cmd), flush=True)
            if not args.dry_run:
                subprocess.run([sys.executable] + cmd, check=True, cwd=EXAMPLE)


if __name__ == "__main__":
    main()
