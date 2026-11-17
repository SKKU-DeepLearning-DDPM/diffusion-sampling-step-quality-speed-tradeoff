#!/usr/bin/env bash
# Run the full experiment in README order, without the under-training check (step 3) and
# the budget decision: seeds 1 and 2 always run. Every step is skipped if its output exists,
# and sweeps skip finished conditions, so rerunning this script resumes where it stopped.
#
# Usage: scripts/run_experiment.sh [runs_dir]   (default: runs)
set -euo pipefail

RUNS="${1:-runs}"
dsq() { uv run diffusion-sampling-step-quality-speed-tradeoff --runs "$RUNS" "$@"; }
step() { echo; echo "=== $(date '+%F %T') $*"; }

step "data statistics"
[[ -f "$RUNS/data_stats.json" ]] || dsq data-stats

for schedule in linear cosine; do
    step "train $schedule"
    [[ -f "$RUNS/$schedule/ckpt.pt" ]] || dsq train --schedule "$schedule"
done

step "classifier"
[[ -f "$RUNS/classifier.pt" ]] || dsq train-classifier

step "reference features"
[[ -f "$RUNS/ref_features.npz" ]] || dsq ref-stats

for seeds in "0" "1 2"; do
    for schedule in linear cosine; do
        step "sweep $schedule, seeds $seeds"
        # shellcheck disable=SC2086
        dsq sweep --schedule "$schedule" --seeds $seeds
    done
    step "analyze"
    dsq analyze
done

for schedule in linear cosine; do
    step "sweep $schedule, iddpm spacing (every step count starts at t=T-1)"
    dsq sweep --schedule "$schedule" --ddim --spacing iddpm --steps 250 100 50 20 10
done

for schedule in linear cosine; do
    step "sweep $schedule, trailing spacing (ddim stride, starts at t=T-1)"
    dsq sweep --schedule "$schedule" --ddim --spacing trailing --steps 250 100 50 20 10
done

for schedule in linear cosine; do
    step "sweep $schedule, quad spacing (comparison with the DDIM paper)"
    dsq sweep --schedule "$schedule" --ddim --spacing quad --steps 100 50 20 10
done

step "analyze"
dsq analyze
step "done"
