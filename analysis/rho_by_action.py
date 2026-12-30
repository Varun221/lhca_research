"""
The chosen gm_rho distribution figure: one row of three panels, all comparing `examine`
(the one action-type the hindsight ratio pushes below 1) against a comparison group:

    examine vs all      | examine vs go (navigation) | examine vs task action (heat/cool/clean)

Raw / position-dependent gm_rho. Each panel: two KDE densities (blue = examine, held fixed
across panels; grey = comparison group), a dashed line at rho=1 (the natural threshold), and
solid lines at the two means. Legend handles are explicit Patches so colors match the fills.
"overlap" = shared area of the two normalised densities (0 disjoint .. 1 identical).

Reads an ALFWorld parquet from score_rollouts.py and writes the figure.

```sh
python analysis/rho_by_action.py --dump <scored>.parquet --out dist_examine_row.png
```
"""
import argparse
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde

ap = argparse.ArgumentParser()
ap.add_argument("--dump", required=True, help="ALFWorld parquet from score_rollouts.py")
ap.add_argument("--out", default="dist_examine_row.png")
args = ap.parse_args()
OUT = args.out

df = pd.read_parquet(args.dump)


def verb(r):
    m = re.search(r"<action>(.*?)</action>", r or "", re.DOTALL | re.I)
    return (m.group(1).strip().lower().split() + [""])[0] if m else ""


df["verb"] = df.response.apply(verb)
xs = np.linspace(0.6, 1.5, 400)
BLUE, GREY, GREY_D = "#2166ac", "#9a9a9a", "#4d4d4d"


def s(mask):
    return df.loc[mask, "gm_rho"].values


examine = s(df.verb.eq("examine"))
# (comparison label, comparison series)
PANELS = [
    ("examine vs all", "all other actions", s(~df.verb.eq("examine"))),
    ("examine vs go", "go (navigate)", s(df.verb.eq("go"))),
    ("examine vs action", "task action (heat/cool/clean)", s(df.verb.isin(["heat", "cool", "clean"]))),
]


def overlap(a, b):
    ka, kb = gaussian_kde(a), gaussian_kde(b)
    da, db = ka(xs), kb(xs)
    return float(np.trapz(np.minimum(da, db), xs) / np.trapz(np.maximum(da, db), xs))


fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharex=True)
ke = gaussian_kde(examine)
for ax, (title, cmp_name, cmp) in zip(axes, PANELS):
    kc = gaussian_kde(cmp)
    ax.fill_between(xs, ke(xs), color=BLUE, alpha=0.35)
    ax.plot(xs, ke(xs), color=BLUE, lw=2)
    ax.fill_between(xs, kc(xs), color=GREY, alpha=0.45)
    ax.plot(xs, kc(xs), color=GREY_D, lw=2)
    ax.axvline(1.0, color="k", ls="--", lw=1.3, alpha=0.85)
    ax.axvline(examine.mean(), color=BLUE, lw=1.6)
    ax.axvline(cmp.mean(), color=GREY_D, lw=1.6)
    ax.text(1.005, ax.get_ylim()[1] * 0.55, r"$\rho=1$", fontsize=9, va="top")
    ax.set_yticks([])
    ax.set_xlim(0.7, 1.45)
    ax.set_xlabel(r"$\rho = h/\pi$", fontsize=10)
    ax.legend(handles=[
        Patch(facecolor=BLUE, alpha=0.5, label=f"examine  (n={len(examine)}, μ={examine.mean():.3f})"),
        Patch(facecolor=GREY, alpha=0.6, label=f"{cmp_name}  (n={len(cmp)}, μ={cmp.mean():.3f})"),
    ], fontsize=8.5, loc="upper right")
    ax.set_title(f"{title}\nseparation {cmp.mean()-examine.mean():+.3f} · overlap {overlap(examine, cmp):.2f}",
                 fontsize=11)

fig.suptitle("ALFWorld: examine (inspection, ρ<1) vs the actions the hindsight ratio credits (ρ>1)\n"
             "raw gm_rho = h/π; examine held fixed (blue) across panels", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.9])
fig.savefig(OUT, dpi=150)
print("wrote", OUT)
