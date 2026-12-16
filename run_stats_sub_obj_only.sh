#!/bin/bash

# Statistical-summary runs (transformers_api_stats.py) for the subjective-only and objective-only
# configurations, for Qwen3-8B and Qwen3-14B. (The combined subjective+objective runs already exist.)
# Output goes to:
#   ./evaluation/<model>/statistical/subjective/<interval>/
#   ./evaluation/<model>/statistical/objective/<interval>/
# Each step runs both models, all 16 participants and all intervals in one call,
# so each model is loaded once per step. Every day is run with seed 0.
#
# Pass a number as the first argument to only process the first N windows per interval (for testing),
# e.g. ./run_stats_sub_obj_only.sh 2
MODELS="../Qwen3-8B ../Qwen3-14B"
PARTICIPANTS="$(seq -s ' ' 1 16)"
INTERVALS="1d 1w 2w 1m"

MAX_DAYS_FLAG=""
if [ -n "$1" ]; then
    MAX_DAYS_FLAG="--max_days $1"
fi

run_step() {
    local step=$1 data_flags=$2
    echo "=== [$step/2] Running with: $data_flags, models $MODELS, intervals $INTERVALS - started $(date '+%H:%M:%S') ==="
    python transformers_api_stats.py \
        --participant_number $PARTICIPANTS \
        --models $MODELS \
        $data_flags \
        --interval $INTERVALS \
        --temperature 0.6 \
        --seed 0 \
        --max_new_tokens 1024 \
        $MAX_DAYS_FLAG
    echo "=== [$step/2] Finished $data_flags at $(date '+%H:%M:%S') ==="
}

run_step 1 "--add_subjective"
run_step 2 "--add_objective"
