#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export CUDA_VISIBLE_DEVICES=0

GRAPH_MODE=horizon
# Pass horizons as separate arguments, for example: bash SEER_graph_only.sh 8 16 32
horizons=(1 2 4 8 16 20)
if (( $# > 0 )); then
    horizons=("$@")
fi

for horizon in "${horizons[@]}"; do
    if [[ ! "$horizon" =~ ^[1-9][0-9]*$ ]]; then
        echo "Invalid horizon: $horizon (expected a positive integer)" >&2
        exit 2
    fi
    cache="checkpoints/graph_spectral/WF151/${GRAPH_MODE}_${horizon}"
    if [[ ! -f "$cache/metadata.json" || ! -f "$cache/arrays.npz" ]]; then
        echo "Missing existing horizon cache: $cache" >&2
        exit 1
    fi
done

for horizon in "${horizons[@]}"; do
    cache="checkpoints/graph_spectral/WF151/${GRAPH_MODE}_${horizon}"
    run_id=$(python -c 'from uuid import uuid4; print(uuid4().hex)')
    run_path="WF151/WF151_G1_GraphOnly/horizon_${horizon}/$run_id"
    mkdir -p "logs/$run_path"
    params=$(printf '{"batch_size":16,"d_model":256,"graph_hidden_dim":32,"graph_spectral_cache_dir":"%s","graph_spectral_data_path":"dataset/forecasting/WF151.csv","graph_spectral_knn_k":10,"graph_spectral_target_channel":[-1],"graph_only_checkpoint":"checkpoints/%s/best.pt","graph_spectral_energy_router":false,"graph_spectral_band_mode":"fixed_index","pred_len":%s,"loss":"MAE","lr":0.0001,"lradj":"type3","norm":true,"num_epochs":30,"patch_len":16,"patience":5,"seq_len":96,"stride":8}' "$cache" "$run_path" "$horizon")
    echo "run=$run_path"
    python -u scripts/run_benchmark.py \
        --config-path rolling_forecast_config.json \
        --data-name-list WF151.csv \
        --strategy-args "{\"horizon\": $horizon, \"num_test\": 1440}" \
        --model-name seer.SEERGraphOnly \
        --model-hyper-params "$params" \
        --gpus 0 --num-workers 1 --timeout 60000 --seed 2021 \
        --save-path "$run_path" > "logs/$run_path/benchmark.log" 2>&1
done
