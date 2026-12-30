"""
One row per scored parquet (from score_rollouts.py): does the response-level rho collapse to 1/pi?

Columns (length-normalized log h, log pi, log rho = per-token means over the response):
  corr_h_pi, slope        corr and OLS slope of log h on log pi (collapse: slope -> 0)
  corr_rho_invpi raw/tn   corr(log rho, -log pi) for raw rho and trajectory-normalized rho (collapse: -> 1)
  gm_h_p50, gm_pi_p50     median per-token geometric-mean probabilities
  gm_rho_p05/p95          spread of the raw ratio
  slice                   fraction of responses with gm_h > 0.95
  slice_gm_pi             mean gm_pi inside that slice (near 1 = the policy is already certain, not a collapse)
  slice_corr raw/tn       corr(log rho, -log pi) inside that slice

```sh
python analysis/rho_vs_invpi.py --dumps <dir with score_rollouts.py outputs>
```
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

NEAR_ONE = 0.95


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else float("nan")


def summarize(d):
    n = d.resp_len.clip(lower=1)
    th, tp = d.log_h / n, d.log_pi / n
    tr = (d.log_h - d.log_pi).clip(-30, 30) / n
    rho = np.exp(tr)
    tr_tn = np.log(rho / rho.groupby(d.traj_uid).transform("mean"))
    near = np.exp(th) > NEAR_ONE
    return {
        "n": len(d),
        "success": d.groupby("traj_uid").success.first().mean(),
        "corr_h_pi": corr(th, tp),
        "slope": float(np.polyfit(tp, th, 1)[0]),
        "corr_rho_invpi_raw": corr(tr, -tp),
        "corr_rho_invpi_tn": corr(tr_tn, -tp),
        "gm_h_p50": float(np.exp(th).median()),
        "gm_pi_p50": float(np.exp(tp).median()),
        "gm_rho_p05": float(rho.quantile(0.05)),
        "gm_rho_p95": float(rho.quantile(0.95)),
        "slice": float(near.mean()),
        "slice_gm_pi": float(np.exp(tp[near]).mean()) if near.any() else float("nan"),
        "slice_corr_raw": corr(tr[near], -tp[near]),
        "slice_corr_tn": corr(tr_tn[near], -tp[near]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--out", default=None, help="optional csv path")
    args = ap.parse_args()

    rows = []
    for path in sorted(glob.glob(os.path.join(args.dumps, "*.parquet"))):
        key = os.path.basename(path)[:-len(".parquet")]
        rows.append({"key": key, **summarize(pd.read_parquet(path))})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(out.round(3).to_string(index=False))
    if args.out:
        out.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
