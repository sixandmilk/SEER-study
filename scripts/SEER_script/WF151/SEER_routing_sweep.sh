#!/usr/bin/env bash
set -u
set -o pipefail

routing_modes=(topk topp)
top_k_values=(2)
top_p_values=(0.7 0.8 0.9)
seeds=(2021)
horizons=(24 48 96 192)
routing_experts=4
shared_experts=1

cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
mkdir -p logs/WF151/SEER-routing || exit 1
batch_dir=$(mktemp -d logs/WF151/SEER-routing/batch.XXXXXXXX) || exit 1
batch_id=${batch_dir##*/}
validation_scores="$batch_dir/validation.tsv"
: > "$validation_scores" || exit 1
succeeded=()
failed=()
base_params='{"batch_size": 16, "d_ff": 512, "d_model": 256, "d_score": 32, "dropout": 0.1, "e_layers": 2, "head_dropout": 0, "loss": "MAE", "lr": 0.0001, "lradj": "type3", "n_heads": 8, "norm": true, "num_epochs": 30, "num_experts": '"$routing_experts"', "patch_len": 16, "patience": 5, "scaling": 1, "score_threshold": 0.5, "seq_len": 96, "stride": 8'

run_experiment() {
    local mode=$1 value=$2 seed=$3 horizon=$4 option id log relative checkpoint params best
    case "$mode" in
        topk) option=k ;;
        topp) option=top_p ;;
    esac
    id="${mode}_${option}${value}_seed${seed}_h${horizon}"
    log="$batch_dir/$id.log"
    relative="WF151/SEER-routing/$batch_id/$id"
    checkpoint="checkpoints/$relative/best.pt"
    params="$base_params, \"routing_mode\": \"$mode\", \"$option\": $value, \"horizon\": $horizon, \"checkpoint_path\": \"$checkpoint\"}"
    if {
        printf 'Experiment %s dataset=WF151.csv %s=%s seed=%s horizon=%s routing_experts=%s shared_experts=%s\n' \
            "$id" "$option" "$value" "$seed" "$horizon" "$routing_experts" "$shared_experts"
        python -u ./scripts/run_benchmark.py --config-path rolling_forecast_config.json \
            --data-name-list WF151.csv --strategy-args "{\"horizon\": $horizon}" \
            --model-name seer.SEER --model-hyper-params "$params" --seed "$seed" \
            --gpus 0 --num-workers 1 --timeout 60000 --save-path "$relative"
    } 2>&1 | tee "$log" &&
        ! grep -q 'Traceback (most recent call last):' "$log" &&
        [[ -s "$checkpoint" ]] &&
        best=$(awk '
            $1 == "SEER" && $2 == "validation_loss" &&
                $3 ~ /^[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$/ {
                if (!found || $3 + 0 < best) best = $3 + 0
                found = 1
            }
            END { if (found) printf "%.12g", best; else exit 1 }
        ' "$log") &&
        printf '%s\t%s\t%s\t%s\t%s\n' "$horizon" "$mode" "$value" "$seed" "$best" >> "$validation_scores"; then
        succeeded+=("$id")
    else
        failed+=("$id")
        printf 'FAILED %s (see %s)\n' "$id" "$log" | tee -a "$log" >&2
    fi
}

for mode in "${routing_modes[@]}"; do
    case "$mode" in
        topk) values=("${top_k_values[@]}") ;;
        topp) values=("${top_p_values[@]}") ;;
        *) printf 'Unknown routing mode %s\n' "$mode" >&2; exit 2 ;;
    esac
    for value in "${values[@]}"; do
        for seed in "${seeds[@]}"; do
            for horizon in "${horizons[@]}"; do
                run_experiment "$mode" "$value" "$seed" "$horizon"
            done
        done
    done
done

{
    printf 'Succeeded (%s)\n' "${#succeeded[@]}"
    if (( ${#succeeded[@]} )); then printf '  %s\n' "${succeeded[@]}"; fi
    printf 'Failed (%s)\n' "${#failed[@]}"
    if (( ${#failed[@]} )); then printf '  %s\n' "${failed[@]}"; fi
    printf 'Validation selection by horizon (mean of best epoch MAE across all seeds)\n'
    python - "$validation_scores" "${#seeds[@]}" "${horizons[@]}" <<'PY'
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
} | tee "$batch_dir/summary.log" || exit 1
(( ${#failed[@]} == 0 ))
