#!/bin/bash

# Statistical-summary runs (transformers_api_stats.py).
# Output goes to ./evaluation/<model>/statistical/<data>/<interval>/
# Each step runs every model, participant and interval in one call; each model is loaded once per step.
# Every day is run with seed 0.
#
# Steps:  1 = subjective + objective   2 = subjective only   3 = objective only
#
# Usage:
#   ./run_stats.sh                              # all steps, both models
#   ./run_stats.sh 2                            # only the first 2 windows per interval (testing)
#   STEPS="2 3" ./run_stats.sh                  # subjective-only and objective-only runs
#   MODELS="../Qwen3-14B" ./run_stats.sh        # one model only
MODELS="${MODELS:-../Qwen3-8B ../Qwen3-14B}"
STEPS="${STEPS:-1 2 3}"
PARTICIPANTS="$(seq -s ' ' 1 16)"
INTERVALS="1d 1w 2w 1m"

MAX_DAYS_FLAG=""
if [ -n "$1" ]; then
    MAX_DAYS_FLAG="--max_days $1"
fi

run_step() {
    local step=$1 data_flags=$2
    echo "=== [$step/3] Running with: $data_flags, models $MODELS, intervals $INTERVALS - started $(date '+%H:%M:%S') ==="
    python transformers_api_stats.py \
        --participant_number $PARTICIPANTS \
        --models $MODELS \
        $data_flags \
        --interval $INTERVALS \
        --temperature 0.6 \
        --seed 0 \
        --max_new_tokens 1024 \
        $MAX_DAYS_FLAG
    echo "=== [$step/3] Finished $data_flags at $(date '+%H:%M:%S') ==="
}

for step in $STEPS; do
    case $step in
        1) run_step 1 "--add_subjective --add_objective" ;;
        2) run_step 2 "--add_subjective" ;;
        3) run_step 3 "--add_objective" ;;
        *) echo "Unknown step: $step (use 1, 2 or 3)"; exit 1 ;;
    esac
done
