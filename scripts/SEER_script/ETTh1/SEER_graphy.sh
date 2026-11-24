#!/usr/bin/env bash
set -u
set -o pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT_DIR" || exit 1
export CUDA_VISIBLE_DEVICES=0

# Edit here. Backbone settings below match ETTh1/SEER.sh.
HORIZONS=(96 192 336 720)
REBUILD_GRAPH=0
GRAPH_ONLY=0
GRAPH_HIDDEN_DIM=32
GRAPH_K=10
SAVE_PATH="ETTh1/SEER-graph-horizon"
LOG_DIR="logs/ETTh1_SEER_graph"
mkdir -p "$LOG_DIR"

# Read the same ratio-based split used by the original benchmark command.
SPLIT=$(python -c 'import json; c=json.load(open("config/rolling_forecast_config.json"))["evaluation_config"]["strategy_args"]; r=c["train_ratio_in_tv"]; r=r.get("ETTh1.csv",r.get("__default__")) if isinstance(r,dict) else r; assert c.get("num_test") is None; t=c.get("target_channel"); t=t.get("ETTh1.csv",t.get("__default__")) if isinstance(t,dict) else t; assert t is None, "ETTh1 must use all channels"; print(c["tv_ratio"],r)') || exit 1
read -r TV_RATIO TRAIN_RATIO <<< "$SPLIT"

run_one() {
    local horizon="$1"
    local d_model=256 patch_len=16 stride=8 num_experts=8 threshold=0.5 lr=0.0001
    case "$horizon" in
        96) ;;
        192) stride=16 ;;
        336) d_model=512; patch_len=24; stride=24; num_experts=4; threshold=0.2 ;;
        720) d_model=512; threshold=0.2; lr=0.001 ;;
        *) echo "Unsupported horizon: $horizon" >&2; return 2 ;;
    esac
    local cache_dir="checkpoints/graph_spectral/ETTh1/horizon_${horizon}"
    local rebuild_args=()
    [[ "$REBUILD_GRAPH" == 1 ]] && rebuild_args+=(--rebuild)
    python -u scripts/validate_graph_spectral.py \
        --data-path dataset/forecasting/ETTh1.csv --cache-dir "$cache_dir" \
        --pred-len "$horizon" --seq-len 96 --patch-len "$patch_len" --stride "$stride" \
        --k "$GRAPH_K" --all-channels --use-ratio-split \
        --tv-ratio "$TV_RATIO" --train-ratio-in-tv "$TRAIN_RATIO" \
        --require-matching-horizon "${rebuild_args[@]}" \
        > "$LOG_DIR/graph_build_${horizon}.log" 2>&1 || return 1
    [[ "$GRAPH_ONLY" == 1 ]] && return 0
    local params
    params=$(printf '{"batch_size":64,"d_ff":512,"d_model":%s,"d_score":32,"dropout":0,"e_layers":1,"head_dropout":0.1,"horizon":%s,"k":2,"loss":"MAE","lr":%s,"lradj":"type3","n_heads":16,"norm":true,"num_epochs":30,"num_experts":%s,"patch_len":%s,"patience":5,"score_threshold":%s,"seq_len":96,"stride":%s,"graph_spectral_enabled":true,"graph_hidden_dim":%s,"graph_spectral_knn_k":%s,"graph_spectral_cache_dir":"%s","graph_spectral_data_path":"dataset/forecasting/ETTh1.csv","graph_spectral_target_channel":null}' \
        "$d_model" "$horizon" "$lr" "$num_experts" "$patch_len" "$threshold" "$stride" "$GRAPH_HIDDEN_DIM" "$GRAPH_K" "$cache_dir")
    python -u scripts/run_benchmark.py --config-path rolling_forecast_config.json \
        --data-name-list ETTh1.csv --strategy-args "{\"horizon\":$horizon}" \
        --model-name seer.SEER --model-hyper-params "$params" \
        --gpus 0 --num-workers 1 --timeout 60000 --save-path "$SAVE_PATH" \
        > "$LOG_DIR/horizon_${horizon}_own_graph.log" 2>&1
    local status=$?
    echo "horizon=$horizon exit=$status" | tee -a "$LOG_DIR/horizon_${horizon}_own_graph.log"
    return "$status"
}
FAILED=0
for horizon in "${HORIZONS[@]}"; do
    if ! run_one "$horizon"; then
        echo "Failed horizon=$horizon; inspect $LOG_DIR" >&2
        FAILED=1
    fi
done
exit "$FAILED"
