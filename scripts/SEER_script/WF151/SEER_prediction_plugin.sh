#!/usr/bin/env bash
set -euo pipefail

# Edit these settings and run this script without arguments.
MODE="plugin"  # both: backbone then plugin; backbone or plugin: run one stage
HORIZONS=(1 2 4 8)
PYTHON_BIN="${PYTHON_BIN:-python}"
PLUGIN_MAE_WEIGHT="${PLUGIN_MAE_WEIGHT:-0.25}"
BACKBONE_ROOT="checkpoints/WF151/SEER_backbone"  # plugin scans this directory

usage() {
    echo "Usage: $0 (uses the settings at the top of the script)" >&2
    echo "       $0 {backbone|plugin} HORIZON BACKBONE_CHECKPOINT" >&2
    echo "       $0 {backbone|plugin} --batch CHECKPOINT_ROOT HORIZON [HORIZON ...]" >&2
    exit 2
}

if (( $# == 0 )) && [[ "$MODE" == plugin ]]; then
    set -- plugin --discover "$BACKBONE_ROOT"
elif (( $# == 0 )); then
    set -- "$MODE" --batch "$BACKBONE_ROOT" "${HORIZONS[@]}"
fi
(( $# >= 3 )) || usage
mode="$1"
[[ "$mode" == both || "$mode" == backbone || "$mode" == plugin ]] || usage
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

check_checkpoint() {
    local backbone_checkpoint="$1"
    case "$mode" in
        backbone)
            if [[ -e "$backbone_checkpoint" ]]; then
                echo "Checkpoint already exists: $backbone_checkpoint" >&2
                exit 2
            fi
            ;;
        plugin)
            if [[ ! -f "$backbone_checkpoint" ]]; then
                echo "Missing SEER backbone checkpoint: $backbone_checkpoint" >&2
                exit 2
            fi
            ;;
    esac
}

run_one() {
    local horizon="$1"
    local backbone_checkpoint="$2"
    local requested_mode="${3:-$mode}"
    local mode="$requested_mode"
    if [[ "$mode" == both ]]; then
        mode=backbone
    fi
    local timestamp run_path params run_root suffix=0

    timestamp=$("$PYTHON_BIN" -c 'from datetime import datetime, timedelta, timezone; print(datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d_%H-%M-%S"))')
    run_root="WF151/SEER_prediction_plugin/$mode/horizon_$horizon"
    mkdir -p "logs/$run_root"
    run_path="$run_root/$timestamp"
    while ! mkdir "logs/$run_path" 2>/dev/null; do
        if [[ ! -d "logs/$run_path" ]]; then
            echo "Cannot create log directory: logs/$run_path" >&2
            return 1
        fi
        suffix=$((suffix + 1))
        run_path="$run_root/${timestamp}_$suffix"
    done
    if [[ "$requested_mode" == both ]]; then
        backbone_checkpoint="checkpoints/$run_path/best.pt"
    fi
    params=$("$PYTHON_BIN" - "$mode" "$horizon" "$backbone_checkpoint" "$run_path" "${GRAPH_PATCH_LEN:-4}" "$PLUGIN_MAE_WEIGHT" <<'PY'
import json
import sys

mode, horizon, checkpoint, run_path, patch_len, mae_weight = sys.argv[1:]
params = dict(
    batch_size=16, d_ff=512, d_model=256, d_score=32, dropout=0.1,
    e_layers=2, head_dropout=0, pred_len=int(horizon), k=2, lr=0.0001,
    lradj="type3", n_heads=8, norm=True, num_epochs=30, num_experts=4,
    patch_len=16, patience=5, scaling=1, score_threshold=0.5, seq_len=96,
    stride=8, loss="MAE", seer_checkpoint=checkpoint,
)
if mode == "plugin":
    params.update(
        graph_spectral_enabled=True, graph_spectral_placement="prediction",
        graph_spectral_backbone_checkpoint=checkpoint,
        graph_prediction_patch_len=int(patch_len),
        graph_spectral_band_mode="learnable_soft",
        seer_checkpoint=f"checkpoints/{run_path}/best.pt", loss="MSE_MAE", loss_mae_weight=float(mae_weight),
    )
print(json.dumps(params))
PY
)

    echo "run=$run_path"
    "$PYTHON_BIN" -u scripts/run_benchmark.py \
        --config-path rolling_forecast_config.json \
        --data-name-list WF151.csv \
        --strategy-args "{\"horizon\": $horizon, \"num_test\": 1440}" \
        --model-name seer.SEER --model-hyper-params "$params" \
        --gpus 0 --num-workers 1 --timeout 60000 --seed 2021 \
        --save-path "$run_path" 2>&1 | tee "logs/$run_path/benchmark.log"

    if [[ "$requested_mode" == both ]]; then
        if [[ ! -s "$backbone_checkpoint" ]]; then
            echo "Missing backbone checkpoint: $backbone_checkpoint" >&2
            return 1
        fi
        run_one "$horizon" "$backbone_checkpoint" plugin
    fi
}

horizons=()
checkpoints=()
if [[ "$2" == --discover && "$mode" == plugin && $# -eq 3 ]]; then
    shopt -s nullglob
    while IFS= read -r horizon; do
        horizon_dir="$3/horizon_$horizon"
        checkpoint="$horizon_dir/best.pt"
        # Timestamp directory names sort oldest to newest.
        for candidate in "$horizon_dir"/*/best.pt; do
            if [[ -s "$candidate" ]]; then
                checkpoint="$candidate"
            fi
        done
        if [[ -s "$checkpoint" ]]; then
            horizons+=("$horizon")
            checkpoints+=("$checkpoint")
        fi
    done < <(
        for horizon_dir in "$3"/horizon_*/; do
            name=${horizon_dir%/}
            name=${name##*/}
            if [[ "$name" =~ ^horizon_([1-9][0-9]*)$ ]]; then
                printf '%s\n' "${BASH_REMATCH[1]}"
            fi
        done | sort -n
    )
    if (( ${#horizons[@]} == 0 )); then
        echo "No usable backbone checkpoints under: $3" >&2
        exit 1
    fi
elif [[ "$2" == --batch ]]; then
    (( $# >= 4 )) || usage
    checkpoint_root="$3"
    shift 3
    for horizon in "$@"; do
        [[ "$horizon" =~ ^[1-9][0-9]*$ ]] || usage
        for previous in "${horizons[@]}"; do
            if [[ "$horizon" == "$previous" ]]; then
                echo "Duplicate horizon: $horizon" >&2
                exit 2
            fi
        done
        horizons+=("$horizon")
        checkpoints+=("$checkpoint_root/horizon_$horizon/best.pt")
    done
else
    [[ $# -eq 3 && "$2" =~ ^[1-9][0-9]*$ ]] || usage
    horizons+=("$2")
    checkpoints+=("$3")
fi

for checkpoint in "${checkpoints[@]}"; do
    check_checkpoint "$checkpoint"
done
if ! "$PYTHON_BIN" -c 'import sys; print("Python:", sys.executable, flush=True); import torch'; then
    echo "Select the project Python with PYTHON_BIN or activate the project environment before running." >&2
    exit 1
fi

for index in "${!horizons[@]}"; do
    if [[ "$mode" == plugin ]]; then
        echo "horizon=${horizons[index]} backbone=${checkpoints[index]}"
    fi
    run_one "${horizons[index]}" "${checkpoints[index]}"
done
