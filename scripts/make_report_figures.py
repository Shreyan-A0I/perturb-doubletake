"""Final-report version of Fig 4: the same panels as make_figures.py, restricted to
one run per model (GEARS strict, scGPT training seed 1, CPA), so it fits a page.

    python scripts/make_report_figures.py --out report/final/figs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as mf  # noqa: E402

REPORT_MODELS = ["gears_strict", "scgpt_strict", "cpa_strict"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="report/final/figs")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = pd.concat([pd.read_csv(Path(args.results) / "baselines.csv"),
                     *[pd.read_csv(Path(args.results) / f"model_{m}.csv") for m in REPORT_MODELS]],
                    ignore_index=True)
    eta = pd.read_csv(Path(args.results) / "eta.csv")
    mf.fig_advantage_vs_eta(res, eta, out)


if __name__ == "__main__":
    main()
