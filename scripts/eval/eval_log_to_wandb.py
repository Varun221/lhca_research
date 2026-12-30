"""Parse a sokoban eval.sh run log and log its per-repeat val metrics to wandb.

The eval run itself is wandb-free (console logger); this reads the metric lines it printed
and logs them separately:
  - each repeat as one wandb step (eval/*), plus a running mean up to that repeat
    (eval/*_running_mean),
  - the across-repeat mean and std as wandb SUMMARY scalars (summary/*_mean, summary/*_std).

The eval logger emits one line per repeat, e.g.:
  step:0 - val/success_rate:0.234 - val/text/test_score:1.234 - ...
so we regex the metrics of interest off each `step:N - ...` line.
"""

import argparse
import re
import statistics

# metric key in the log -> short name used for the wandb metric
METRICS = {
    "val/success_rate": "success_rate",
}


def parse_log(path):
    """Return {step: {short_name: value}} for every `step:N - ...` metric line in the log."""
    val_re = {k: re.compile(re.escape(k) + r":(-?[0-9.]+)") for k in METRICS}
    step_re = re.compile(r"step:(\d+) - ")
    rows = {}
    with open(path) as f:
        for line in f:
            m = step_re.search(line)
            if not m or "val/success_rate" not in line:
                continue
            step = int(m.group(1))
            row = {}
            for key, short in METRICS.items():
                vm = val_re[key].search(line)
                if vm:
                    row[short] = float(vm.group(1))
            if row:
                rows[step] = row  # last occurrence per step wins (dedup tee/console echo)
    return dict(sorted(rows.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--project", default="lhca_research")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--model-path", default="")
    args = ap.parse_args()

    rows = parse_log(args.log)
    if not rows:
        print(f"[eval_log_to_wandb] no metric lines found in {args.log}; nothing logged.")
        return

    import wandb

    run = wandb.init(
        project=args.project, name=args.run_name,
        config={"ckpt": args.ckpt, "model_path": args.model_path, "n_repeats": len(rows)},
    )

    seen = {short: [] for short in METRICS.values()}
    for step, row in rows.items():
        payload = {}
        for short, val in row.items():
            seen[short].append(val)
            payload[f"eval/{short}"] = val
            payload[f"eval/{short}_running_mean"] = statistics.fmean(seen[short])
        wandb.log(payload, step=step)

    print(f"[eval_log_to_wandb] {len(rows)} repeats parsed from {args.log}")
    for short, vals in seen.items():
        if not vals:
            continue
        mean = statistics.fmean(vals)
        std = statistics.stdev(vals) if len(vals) > 1 else 0.0
        run.summary[f"summary/{short}_mean"] = mean
        run.summary[f"summary/{short}_std"] = std
        print(f"  {short}: mean={mean:.4f} std={std:.4f}  (n={len(vals)}, values={[round(v, 4) for v in vals]})")

    wandb.finish()


if __name__ == "__main__":
    main()
