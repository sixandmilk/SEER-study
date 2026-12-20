#!/usr/bin/env bash
set -u
set -o pipefail

# Use (topk), (topp), or (topk topp). Command-line modes override this list.
ROUTING_MODES=(topk)
TOP_K_VALUES=(2)
TOP_P_VALUES=(0.9)
SEEDS=(2021)
HORIZONS=(1 2 4 8 16 20 24)
NUM_TEST=1440
RECENT_YEARS=1      # Set to null for the full history.
ROUTING_EXPERTS=8
SHARED_EXPERTS=1    # Fixed by the SEER architecture.

MOE_BALANCE_TYPE="${MOE_BALANCE_TYPE:-xcpd}"
XCPD_BALANCE_WEIGHT="${XCPD_BALANCE_WEIGHT:-1.0}"
XCPD_BALANCE_EPS=1e-8
GPU="${GPU:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ "$SHARED_EXPERTS" != 1 ]]; then
    echo "SEER has one shared expert. SHARED_EXPERTS must be 1." >&2
    exit 2
fi
if (( $# )); then
    ROUTING_MODES=("$@")
fi
for mode in "${ROUTING_MODES[@]}"; do
    case "$mode" in
        topk|topp) ;;
        *) echo "Unknown routing mode: $mode (use topk or topp)" >&2; exit 2 ;;
    esac
done

cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
export CUDA_VISIBLE_DEVICES="$GPU"

case "$MOE_BALANCE_TYPE" in
    xcpd) root="WF151/SEER_E4_xcpd_balance" ;;
    original) root="WF151/SEER_original_balance" ;;
    *) echo "Unknown MOE_BALANCE_TYPE: $MOE_BALANCE_TYPE" >&2; exit 2 ;;
esac
mkdir -p "logs/$root" || exit 1
timestamp=$(date '+%Y-%m-%d_%H-%M-%S') || exit 1
batch="$root/batch.$timestamp"
suffix=1
while ! mkdir "logs/$batch" 2>/dev/null; do
    [[ -d "logs/$batch" ]] || exit 1
    batch="$root/batch.${timestamp}_$suffix"
    ((suffix += 1))
done
validation_scores="logs/$batch/validation.tsv"
: > "$validation_scores" || exit 1

run_one() {
    local mode=$1 option=$2 value=$3 seed=$4 horizon=$5 id=$6
    local relative="$batch/$id"
    local log="logs/$relative/train.log"
    local stats="logs/$relative/routing_stats.csv"
    local checkpoint="checkpoints/$relative/best.pt"
    local params best
    mkdir "logs/$relative" || return 1
    if [[ -e "checkpoints/$relative" || -e "result/$relative" ]]; then
        echo "Existing experiment directory for $relative" | tee "$log" >&2
        return 1
    fi

    # Only pass the routing parameter used by this experiment.
    params=$(cat <<JSON
{
    "batch_size": 16, "d_ff": 512, "d_model": 256, "d_score": 32,
    "dropout": 0.1, "e_layers": 2, "head_dropout": 0, "pred_len": $horizon,
    "loss": "MAE", "lr": 0.0001, "lradj": "type3", "n_heads": 8, "norm": true,
    "num_epochs": 30, "patch_len": 16, "patience": 5, "scaling": 1,
    "score_threshold": 0.5, "seq_len": 96, "stride": 8,
    "routing_mode": "$mode", "$option": $value, "num_experts": $ROUTING_EXPERTS,
    "moe_balance_type": "$MOE_BALANCE_TYPE", "xcpd_balance_weight": $XCPD_BALANCE_WEIGHT,
    "xcpd_balance_eps": $XCPD_BALANCE_EPS, "checkpoint_path": "$checkpoint",
    "routing_stats_path": "$stats"
}
JSON
    ) || return 1
    {
        echo "Experiment $id dataset=WF151.csv mode=$mode $option=$value seed=$seed horizon=$horizon GPU=$GPU recent_years=$RECENT_YEARS num_test=$NUM_TEST routing_experts=$ROUTING_EXPERTS shared_experts=$SHARED_EXPERTS moe_balance_type=$MOE_BALANCE_TYPE"
        echo "$params"
        "$PYTHON_BIN" -u ./scripts/run_benchmark.py \
            --config-path rolling_forecast_config.json --data-name-list WF151.csv \
            --strategy-args "{\"horizon\": $horizon, \"num_test\": $NUM_TEST, \"recent_years\": $RECENT_YEARS}" \
            --model-name seer.SEER --model-hyper-params "$params" --seed "$seed" \
            --gpus "$GPU" --num-workers 1 --timeout 60000 --save-path "$relative"
    } 2>&1 | tee "$log" || return 1

    # The benchmark can record failures in a report even when its process exits zero.
    [[ -s "$checkpoint" && -s "$stats" ]] || return 1
    if grep -q 'Traceback (most recent call last):' "$log"; then
        return 1
    fi
    compgen -G "result/$relative/test_report*.csv" > /dev/null || return 1
    best=$(awk '
        { sub(/\r$/, "") }
        $1 == "SEER" && $2 == "validation_loss" &&
            $3 ~ /^[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$/ {
            if (!found || $3 + 0 < best) best = $3 + 0
            found = 1
        }
        END { if (found) printf "%.12g", best; else exit 1 }
    ' "$log") || return 1
    printf '%s\t%s\t%s\t%s\t%s\n' "$horizon" "$mode" "$value" "$seed" "$best" >> "$validation_scores"
}

succeeded=()
failed=()
for mode in "${ROUTING_MODES[@]}"; do
    case "$mode" in
        topk) option=k; values=("${TOP_K_VALUES[@]}") ;;
        topp) option=top_p; values=("${TOP_P_VALUES[@]}") ;;
    esac
    for value in "${values[@]}"; do
        for seed in "${SEEDS[@]}"; do
            for horizon in "${HORIZONS[@]}"; do
                id="${mode}_${option}${value}_seed${seed}_h${horizon}"
                if run_one "$mode" "$option" "$value" "$seed" "$horizon" "$id"; then
                    succeeded+=("$id")
                else
                    failed+=("$id")
                    echo "FAILED $id (see logs/$batch/$id/train.log)" >&2
                fi
            done
        done
    done
done

{
    echo "Succeeded (${#succeeded[@]}) ${succeeded[*]}"
    echo "Failed (${#failed[@]}) ${failed[*]}"
    "$PYTHON_BIN" - "$validation_scores" "${#SEEDS[@]}" "${HORIZONS[@]}" <<'PY' || exit 1
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

path, seed_count, *horizons = sys.argv[1:]
scores = defaultdict(dict)
for row in Path(path).read_text().splitlines():
    horizon, mode, value, seed, loss = row.split()
    scores[horizon, mode, value][seed] = float(loss)

for horizon in horizons:
    candidates = [
        (mean(losses.values()), mode, value)
        for (length, mode, value), losses in scores.items()
        if length == horizon and len(losses) == int(seed_count)
    ]
    if candidates:
        loss, mode, value = min(candidates)
        option = "k" if mode == "topk" else "top_p"
        print(f"horizon={horizon} mode={mode} {option}={value} validation_mae={loss:.8g}")
    else:
        print(f"horizon={horizon} no candidate completed all seeds")
PY
    "$PYTHON_BIN" ./scripts/SEER_script/export_routing_metrics.py "result/$batch" \
        --succeeded "${succeeded[@]}" --failed "${failed[@]}"
} | tee "logs/$batch/summary.log" || exit 1
(( ${#failed[@]} == 0 ))
