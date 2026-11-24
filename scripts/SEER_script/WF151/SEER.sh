#!/usr/bin/env bash

set -u
set -o pipefail

# Allow this script to be launched from any directory.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT_DIR" || exit 1

export CUDA_VISIBLE_DEVICES=0

mkdir -p logs/WF151_SEER_graph

DATA_NAME="WF151.csv"
MODEL_NAME="seer.SEER"
SAVE_PATH="WF151/SEER-graph-horizon"
GPU_ID=0
NUM_TEST=1440

# Experiment settings: edit here, then run this script without arguments.
GRAPH_MODE="horizon"      # horizon：独立图谱；shared：共享图谱
REBUILD_GRAPH=0           # 1：强制重建；0：复用有效缓存
GRAPH_ONLY=0              # 1：只构图；0：构图后训练
HORIZONS=(8)  # 要运行的预测长度
ENERGY_ROUTER=1           # 0：F0；1：阶段1，使用 HORIZONS，seed=2021
[[ "${1:-}" == "--energy-router" ]] && ENERGY_ROUTER=1
BAND_MODE=""
BAND_SHARPNESS=20
case "${1:-}" in
    --band-mode)
        BAND_MODE="${2:-}"
        case "$BAND_MODE" in
            fixed_index|fixed_soft|learnable_soft) ENERGY_ROUTER=0 ;;
            *) echo "Usage: $0 --band-mode {fixed_index|fixed_soft|learnable_soft}" >&2; exit 2 ;;
        esac ;;
esac
LOG_DIR="logs/WF151_SEER_graph"
STAGE_ARGS=()
CACHE_ARGS=()
if [[ "$ENERGY_ROUTER" == 1 || -n "$BAND_MODE" ]]; then
    GRAPH_MODE="horizon"
    REBUILD_GRAPH=0
    GRAPH_ONLY=0
    RUN_ID=$(python -c 'from datetime import datetime, timedelta, timezone; from uuid import uuid4; print(datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d_%H-%M-%S") + "_" + uuid4().hex[:8])') || exit 1
    if [[ -n "$BAND_MODE" ]]; then
        RUN_PATH="WF151/WF151_S2_Bands/$BAND_MODE/$RUN_ID"
    else
        RUN_PATH="WF151/WF151_S1_EnergyRouter/$RUN_ID"
    fi
    LOG_DIR="logs/$RUN_PATH"
    CHECKPOINT_DIR="checkpoints/$RUN_PATH"
    mkdir -p "$LOG_DIR" "$CHECKPOINT_DIR" || exit 1
    STAGE_ARGS=(--seed 2021)
    CACHE_ARGS=(--reuse-legacy-cache)
    echo "run=$RUN_ID logs=$LOG_DIR checkpoints=$CHECKPOINT_DIR"
fi
[[ "$GRAPH_MODE" == shared || "$GRAPH_MODE" == horizon ]] || { echo "Invalid graph mode" >&2; exit 2; }
[[ ${#HORIZONS[@]} -gt 0 ]] || { echo "Provide at least one horizon" >&2; exit 2; }
for horizon in "${HORIZONS[@]}"; do
    [[ "$horizon" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid horizon: $horizon" >&2; exit 2; }
done
if [[ "$GRAPH_MODE" == shared && ( "$REBUILD_GRAPH" == 1 || "$GRAPH_ONLY" == 1 ) ]]; then
    echo "REBUILD_GRAPH=1 or GRAPH_ONLY=1 requires GRAPH_MODE=horizon" >&2
    exit 2
fi
if [[ "$GRAPH_MODE" == horizon ]]; then
    SAVE_PATH="WF151/SEER-graph-horizon"
fi
if [[ "$ENERGY_ROUTER" == 1 || -n "$BAND_MODE" ]]; then
    SAVE_PATH="$RUN_PATH"
fi

run_one() {
    local horizon="$1"
    local save_path="$SAVE_PATH"
    local log_file="$LOG_DIR/horizon_${horizon}.log"
    local cache_dir="checkpoints/graph_spectral/WF151"
    if [[ "$GRAPH_MODE" == horizon ]]; then
        cache_dir="checkpoints/graph_spectral/WF151/horizon_${horizon}"
        log_file="$LOG_DIR/horizon_${horizon}_own_graph.log"
        local rebuild_args=()
        [[ "$REBUILD_GRAPH" == 1 ]] && rebuild_args+=(--rebuild)
        # Build once before training; existing caches are checked by the builder.
        if ! python -u scripts/validate_graph_spectral.py \
            --data-path "dataset/forecasting/$DATA_NAME" \
            --cache-dir "$cache_dir" --pred-len "$horizon" --require-matching-horizon \
            --seq-len 96 --patch-len 16 --stride 8 --k 10 \
            --num-test "$NUM_TEST" --target-channel -1 "${rebuild_args[@]}" "${CACHE_ARGS[@]}" \
            > "$LOG_DIR/graph_build_${horizon}.log" 2>&1; then
            echo "Graph build/check failed for horizon=$horizon; see $LOG_DIR/graph_build_${horizon}.log" >&2
            return 1
        fi
        [[ "$GRAPH_ONLY" == 1 ]] && return 0
    fi
    local model_hyper_params

    model_hyper_params=$(printf \
        '{"batch_size": 16, "d_ff": 512, "d_model": 256, "d_score": 32, "dropout": 0.1, "e_layers": 2, "graph_hidden_dim": 32, "graph_spectral_cache_dir": "checkpoints/graph_spectral/WF151", "graph_spectral_data_path": "dataset/forecasting/WF151.csv", "graph_spectral_enabled": true, "graph_spectral_knn_k": 10, "graph_spectral_target_channel": [-1], "head_dropout": 0, "pred_len": %s, "k": 2, "loss": "MAE", "lr": 0.0001, "lradj": "type3", "n_heads": 8, "norm": true, "num_epochs": 30, "num_experts": 4, "patch_len": 16, "patience": 5, "scaling": 1, "score_threshold": 0.5, "seq_len": 96, "stride": 8}' \
        "$horizon")
    model_hyper_params="${model_hyper_params/checkpoints\/graph_spectral\/WF151/$cache_dir}"
    if [[ ${#STAGE_ARGS[@]} -gt 0 ]]; then
        save_path="$SAVE_PATH/horizon_${horizon}"
        if [[ -n "$BAND_MODE" ]]; then
            model_hyper_params="${model_hyper_params%\}}, \"graph_spectral_energy_router\": false, \"graph_spectral_band_mode\": \"$BAND_MODE\", \"graph_spectral_band_sharpness\": $BAND_SHARPNESS, \"spectral_band_checkpoint\": \"$CHECKPOINT_DIR/horizon_${horizon}.pt\"}"
        else
            model_hyper_params="${model_hyper_params%\}}, \"graph_spectral_energy_router\": true, \"energy_router_checkpoint\": \"$CHECKPOINT_DIR/horizon_${horizon}.pt\"}"
        fi
        sha256sum "$cache_dir/metadata.json" "$cache_dir/arrays.npz" > "$LOG_DIR/cache_${horizon}.sha256" || return 1
    fi

    echo "[$(date '+%F %T')] start horizon=${horizon}; log=${log_file}"

    python -u ./scripts/run_benchmark.py \
        --config-path "rolling_forecast_config.json" \
        --data-name-list "$DATA_NAME" \
        --strategy-args "{\"horizon\": ${horizon}, \"num_test\": ${NUM_TEST}}" \
        --model-name "$MODEL_NAME" \
        --model-hyper-params "$model_hyper_params" \
        --gpus "$GPU_ID" \
        --num-workers 1 \
        --timeout 60000 \
        "${STAGE_ARGS[@]}" \
        --save-path "$save_path" \
        > "$log_file" 2>&1

    local status=$?
    echo "[$(date '+%F %T')] finish horizon=${horizon}; exit=${status}" | tee -a "$log_file"
    return "$status"
}

# Run horizons sequentially so only one experiment uses GPU 0 at a time.
FAILED=0

for horizon in "${HORIZONS[@]}"; do
    if ! run_one "$horizon"; then
        FAILED=1
    fi
done

exit "$FAILED"
