"""Aggregate probability-of-improvement table (Agarwal et al. 2021).

DATA holds the paper's per-seed success rates; run `python analysis/prob_improvement.py`
to print the aggregate probability-of-improvement tables (main comparison and LHCA vs
rho=1). Replace DATA with your own per-seed results to compare new runs.
"""
import random

# DATA[cell][method] = list of per-seed values.
# ALFWorld: unseen (out-of-distribution) tasks; Sokoban: 5 x 128 puzzles; BabyAI: held-out val at step 150.
DATA = {
    "ALF out 1.5B": {
        "GRPO": [64.9, 59.7, 71.6, 61.9, 74.6],
        "GiGPO": [89.6, 90.3, 88.1, 79.1, 73.1],
        "PRIME": [17.9, 30.6, 29.9, 14.2, 38.1],
        "iStar": [0.0, 3.0, 6.0, 0.0, 0.0],
        "HCAPO_oT": [91.0, 91.8, 85.8, 87.3, 84.3],
        "HCAPO_tt": [89.6, 91.0, 82.1, 86.6, 83.6],
        "LHCA_oT": [92.5, 85.8, 77.6, 88.1, 91.0],
        "LHCA_tt": [83.6, 82.8, 86.6, 91.0, 90.3],
        "GiGPOLHCA_oT": [82.8, 86.6, 79.9, 84.3, 88.1],
        "GiGPOLHCA_tt": [85.1, 84.3, 88.8, 90.3, 89.6],
    },
    "ALF out 3B": {
        "GRPO": [69.4, 72.4, 70.9, 76.1, 76.9],
        "GiGPO": [83.6, 91.0, 85.1, 85.8, 88.8],
        "PRIME": [47.0, 45.5, 47.8, 44.8, 46.3],
        "iStar": [26.1, 23.9, 21.6, 33.6],  # seed 4 (0.0, collapsed) excluded
        "HCAPO_oT": [82.1, 85.1, 86.6, 83.6, 85.8],
        "HCAPO_tt": [82.8, 87.3, 87.3, 86.6, 91.8],
        "LHCA_oT": [83.6, 82.8, 83.6, 85.1, 86.6],
        "LHCA_tt": [88.1, 88.8, 80.6, 85.1, 86.6],
        "GiGPOLHCA_oT": [90.3, 93.3, 91.0, 93.3, 91.0],
        "GiGPOLHCA_tt": [91.8, 87.3, 91.0, 88.1, 85.8],
    },
    "ALF out 7B": {
        "GRPO": [74.6, 85.1, 79.1, 81.3, 80.6],
        "GiGPO": [90.3, 73.9, 93.3, 87.3, 74.6],
        "PRIME": [60.4, 70.1, 67.2, 52.2, 75.4],
        "iStar": [32.8, 53.7, 33.6, 32.1, 38.1],
        "HCAPO_oT": [79.9, 88.8, 86.6, 82.1, 85.8],
        "HCAPO_tt": [85.8, 82.1, 86.6, 90.3, 91.0],
        "LHCA_oT": [88.1, 90.3, 87.3, 89.6, 82.8],
        "LHCA_tt": [90.3, 85.8, 89.6, 86.6, 87.3],
        "GiGPOLHCA_oT": [85.1, 89.6, 91.0, 85.1, 93.3],
        "GiGPOLHCA_tt": [92.5, 89.6, 92.5, 88.8, 89.6],
    },
    "Sokoban 1.5B": {
        "GRPO": [43.3, 37.5, 44.7, 39.1, 41.4],
        "GiGPO": [48.3, 42.3, 44.7, 40.8, 39.1],
        "PRIME": [14.7, 15.6, 23.3, 38.0, 38.4],
        "iStar": [30.8, 29.3, 24.4, 30.2, 30.8],
        "HCAPO_oT": [47.8, 40.3, 48.7, 50.8, 38.1],
        "HCAPO_tt": [42.2, 45.0, 34.5, 43.1, 45.5],
        "LHCA_oT": [43.9, 39.0, 34.1, 43.1, 53.3],
        "LHCA_tt": [52.9, 49.4, 47.0, 35.8, 53.8],
        "GiGPOLHCA_oT": [40.2, 47.5, 39.7, 46.4, 48.8],
        "GiGPOLHCA_tt": [41.9, 43.9, 50.5, 37.8, 39.6],
    },
    "Sokoban 3B": {
        "GRPO": [33.0, 51.2, 16.0, 45.3, 23.3],
        "GiGPO": [36.7, 46.9, 45.0, 47.5, 43.8],
        "PRIME": [32.2, 34.2, 36.7, 45.2, 46.0],
        "iStar": [31.1, 28.7, 39.2, 16.3],  # seed 1 (0.0, collapsed) excluded
        "HCAPO_oT": [31.9, 43.4, 42.3, 34.5, 42.2],
        "HCAPO_tt": [41.7, 45.5, 36.6, 43.1, 42.2],
        "LHCA_oT": [49.5, 51.0, 41.9, 47.5, 40.8],
        "LHCA_tt": [54.2, 26.7, 48.3, 45.9, 49.7],
        "GiGPOLHCA_oT": [43.1, 41.6, 44.8, 60.1, 44.1],
        "GiGPOLHCA_tt": [50.9, 68.1, 51.3, 46.7, 50.6],
    },
    "Sokoban 7B": {
        "GRPO": [49.1, 77.0, 60.3, 62.8, 30.5],
        "GiGPO": [34.8, 81.4, 54.8, 76.0, 39.1],
        "PRIME": [55.8, 23.8, 66.3, 24.7, 52.2],
        "iStar": [19.9, 35.6, 44.2, 30.0, 38.3],
        "HCAPO_oT": [38.8, 27.6, 52.7, 37.2, 5.3],
        "HCAPO_tt": [26.3, 35.6, 33.4, 42.1, 55.2],
        "LHCA_oT": [51.3, 70.0, 53.8, 50.6, 37.6],
        "LHCA_tt": [60.1, 43.3, 51.1, 50.9, 44.4],
        "GiGPOLHCA_oT": [68.6, 56.7, 54.8, 68.1, 69.1],
        "GiGPOLHCA_tt": [66.5, 68.4, 64.5, 48.1, 65.0],
    },
    "BabyAI 7B": {
        "GRPO": [38.0, 28.0, 37.0],
        "GiGPO": [38.5, 26.5, 39.0],
        "PRIME": [28.0, 29.0, 28.5],
        "iStar": [0.0, 11.0, 0.0],
        "HCAPO_oT": [35.5, 33.5, 37.5],
        "HCAPO_tt": [32.0, 30.0, 37.5],
        "LHCA_oT": [42.5, 39.5, 39.0],
        "LHCA_tt": [41.5, 37.5, 39.5],
        # GiGPO+LHCA not run for BabyAI.
    },
}

# rho=1 ablation of LHCA (lhca_clip_min=lhca_clip_max=1), same cells and metric as DATA.
# (ALFWorld out-of-dist `All`, Sokoban, BabyAI val/success_rate/all at step 150; BabyAI's o_T is return_r).
RHO1 = {
    "ALF out 1.5B": {"RHO1_oT": [87.3, 87.3, 90.3, 88.1, 82.1], "RHO1_tt": [82.1, 86.6, 82.1]},
    "Sokoban 1.5B": {"RHO1_oT": [38.0, 39.1, 41.7], "RHO1_tt": [50.3, 37.6, 42.7, 45.3, 46.1]},
    "BabyAI 7B": {"RHO1_oT": [37.0, 39.0, 37.0], "RHO1_tt": [41.5, 40.0, 38.0]},
}
for _cell, _methods in RHO1.items():
    DATA[_cell].update(_methods)

# (A name, B name, [(A key, B key), ...]): each (cell, key pair) is one stratum; P is averaged over strata.
RHO1_COMPARISONS = [
    ("LHCA (o_T)", "ρ=1 (o_T)", [("LHCA_oT", "RHO1_oT")]),
    ("LHCA (τ>t)", "ρ=1 (τ>t)", [("LHCA_tt", "RHO1_tt")]),
    ("LHCA (o_T + τ>t)", "ρ=1 (o_T + τ>t)", [("LHCA_oT", "RHO1_oT"), ("LHCA_tt", "RHO1_tt")]),
]

# Each comparison pairs a method key with a display name for the table.
COMPARISONS = [
    ("LHCA (o_T)", "LHCA_oT", "GRPO", "GRPO"),
    ("LHCA (o_T)", "LHCA_oT", "GiGPO", "GiGPO"),
    ("LHCA (o_T)", "LHCA_oT", "PRIME", "PRIME"),
    ("LHCA (o_T)", "LHCA_oT", "iStar", "iStar"),
    ("LHCA (o_T)", "LHCA_oT", "HCAPO (o_T)", "HCAPO_oT"),
    ("LHCA (τ>t)", "LHCA_tt", "GRPO", "GRPO"),
    ("LHCA (τ>t)", "LHCA_tt", "GiGPO", "GiGPO"),
    ("LHCA (τ>t)", "LHCA_tt", "PRIME", "PRIME"),
    ("LHCA (τ>t)", "LHCA_tt", "iStar", "iStar"),
    ("LHCA (τ>t)", "LHCA_tt", "HCAPO (τ>t)", "HCAPO_tt"),
    ("GiGPO+LHCA (o_T)", "GiGPOLHCA_oT", "GRPO", "GRPO"),
    ("GiGPO+LHCA (o_T)", "GiGPOLHCA_oT", "HCAPO (o_T)", "HCAPO_oT"),
    ("GiGPO+LHCA (o_T)", "GiGPOLHCA_oT", "GiGPO", "GiGPO"),
    ("GiGPO+LHCA (o_T)", "GiGPOLHCA_oT", "LHCA (o_T)", "LHCA_oT"),
    ("GiGPO+LHCA (τ>t)", "GiGPOLHCA_tt", "GRPO", "GRPO"),
    ("GiGPO+LHCA (τ>t)", "GiGPOLHCA_tt", "HCAPO (τ>t)", "HCAPO_tt"),
    ("GiGPO+LHCA (τ>t)", "GiGPOLHCA_tt", "GiGPO", "GiGPO"),
    ("GiGPO+LHCA (τ>t)", "GiGPOLHCA_tt", "LHCA (τ>t)", "LHCA_tt"),
]

N_BOOTSTRAP = 20000


def p_improvement(a, b):
    """P(random seed of a > random seed of b), ties count 1/2."""
    wins = sum((x > y) + 0.5 * (x == y) for x in a for y in b)
    return wins / (len(a) * len(b))


def cells_for(a_key, b_key):
    return [c for c, methods in DATA.items() if a_key in methods and b_key in methods]


def aggregate_p(a_key, b_key, cells, resample=False, rng=None):
    vals = []
    for cell in cells:
        a = DATA[cell][a_key]
        b = DATA[cell][b_key]
        if resample:
            a = [rng.choice(a) for _ in a]
            b = [rng.choice(b) for _ in b]
        vals.append(p_improvement(a, b))
    return sum(vals) / len(vals)


def bootstrap_ci(a_key, b_key, cells, n=N_BOOTSTRAP):
    rng = random.Random(0)
    samples = sorted(aggregate_p(a_key, b_key, cells, resample=True, rng=rng) for _ in range(n))
    lo = samples[int(0.025 * n)]
    hi = samples[int(0.975 * n) - 1]
    return lo, hi


def strata_p(strata, resample=False, rng=None):
    """Mean of P(a > b) over (cell, a_key, b_key) strata, optionally resampling seeds within each stratum."""
    vals = []
    for cell, a_key, b_key in strata:
        a, b = DATA[cell][a_key], DATA[cell][b_key]
        if resample:
            a = [rng.choice(a) for _ in a]
            b = [rng.choice(b) for _ in b]
        vals.append(p_improvement(a, b))
    return sum(vals) / len(vals)


def strata_ci(strata, n=N_BOOTSTRAP):
    rng = random.Random(0)
    samples = sorted(strata_p(strata, resample=True, rng=rng) for _ in range(n))
    return samples[int(0.025 * n)], samples[int(0.975 * n) - 1]


def main():
    print("| A vs B | P(A > B) [95% CI] |")
    print("|---|---|")
    for a_name, a_key, b_name, b_key in COMPARISONS:
        cells = cells_for(a_key, b_key)
        p = aggregate_p(a_key, b_key, cells)
        lo, hi = bootstrap_ci(a_key, b_key, cells)
        print(f"| {a_name} vs {b_name} | {p:.2f} [{lo:.2f}, {hi:.2f}] |")

    cells = list(RHO1)
    print()
    print("| A vs B | " + " | ".join(cells) + " | Aggregate [95% CI] |")
    print("|---|" + "---|" * (len(cells) + 1))
    for a_name, b_name, pairs in RHO1_COMPARISONS:
        per_cell = [strata_p([(c, a, b) for a, b in pairs]) for c in cells]
        strata = [(c, a, b) for c in cells for a, b in pairs]
        p = strata_p(strata)
        lo, hi = strata_ci(strata)
        print(f"| {a_name} vs {b_name} | " + " | ".join(f"{v:.2f}" for v in per_cell) + f" | {p:.2f} [{lo:.2f}, {hi:.2f}] |")


if __name__ == "__main__":
    main()
