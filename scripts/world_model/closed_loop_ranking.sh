#!/bin/bash
# Run the closed-loop ranking evaluation sharded over several worker processes, then analyze.
#
# Usage (from the project root):
#   ./scripts/world_model/closed_loop_ranking.sh OUT_DIR [NUM_WORKERS=3] [-- RUN_ARGS...]
#
# RUN_ARGS are passed unchanged to `closed_loop_ranking.py run` (see its --help), for example
# --policy, --dynamics, --seed-filter, --pass-at-k-dir, --num-seeds, --runs, --lams, --random.
# Each worker needs about 2.6 GB of GPU memory with the DINOv2 policy, so 3 fit on an 8 GB GPU.
# Finished episodes are skipped, so re-running the same command resumes an interrupted run.
#
# Examples:
#   # all 100 start states, 3 runs each, DINOv2 policy
#   ./scripts/world_model/closed_loop_ranking.sh results/closed_loop_ranking_dinov2_all 3 -- \
#       --policy checkpoints/imitation_policy/dino_v2_fm_nut_assembly_policy.pt \
#       --seed-filter all --num-seeds 100 --runs 3 --lams 0 --random
#
#   # only the start states the DINOv2 policy sometimes solves and sometimes fails
#   ./scripts/world_model/closed_loop_ranking.sh results/closed_loop_ranking_dinov2_mixed 3 -- \
#       --policy checkpoints/imitation_policy/dino_v2_fm_nut_assembly_policy.pt \
#       --seed-filter mixed --pass-at-k-dir results/pass_at_k_dinov2 --num-seeds 100 --runs 4 --lams 0 --random

set -u

usage() { echo "Usage: $0 OUT_DIR [NUM_WORKERS=3] [-- RUN_ARGS...]" >&2; exit 1; }

[[ $# -ge 1 && "$1" != "--" ]] || usage
OUT_DIR=$1; shift
NUM_WORKERS=3
if [[ $# -ge 1 && "$1" != "--" ]]; then
    NUM_WORKERS=$1; shift
fi
if [[ $# -ge 1 ]]; then
    [[ "$1" == "--" ]] || usage
    shift
fi
RUN_ARGS=("$@")

if ! [[ "$NUM_WORKERS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: NUM_WORKERS must be a positive integer (got '$NUM_WORKERS')." >&2
    usage
fi

mkdir -p "$OUT_DIR"
echo "Launching $NUM_WORKERS workers -> $OUT_DIR (logs: $OUT_DIR/log_w*.txt)"
echo "run args: ${RUN_ARGS[*]:-(defaults)}"

pids=()
# Ctrl-C stops all workers instead of leaving them running in the background.
trap 'echo "Interrupted, stopping workers..." >&2; kill "${pids[@]}" 2>/dev/null; exit 130' INT TERM

for ((w = 0; w < NUM_WORKERS; w++)); do
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.world_model.closed_loop_ranking \
        --out-dir "$OUT_DIR" run "${RUN_ARGS[@]}" \
        --worker "$w" --num-workers "$NUM_WORKERS" > "$OUT_DIR/log_w$w.txt" 2>&1 &
    pids+=($!)
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done

if (( failed )); then
    echo "At least one worker failed (see $OUT_DIR/log_w*.txt); skipping analyze." >&2
    exit 1
fi

python -m scripts.world_model.closed_loop_ranking --out-dir "$OUT_DIR" analyze
