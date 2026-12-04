#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Set multiple horizons here for a batch run.
# Usage: bash scripts/SEER_script/ETTh1/SEER_graph_only.sh
#        bash scripts/SEER_script/ETTh1/SEER_graph_only.sh 96
if [[ $# -gt 0 ]]; then
    HORIZONS=("$@")
else
    HORIZONS=(96 192 336 720)
fi

run_one() {
    local horizon="$1"
    local d_model patch_len stride graph_hidden_dim
    case "$horizon" in
        96)
            d_model=256; patch_len=16; stride=8; graph_hidden_dim=32 ;;
        192)
            d_model=256; patch_len=16; stride=16; graph_hidden_dim=32 ;;
        336)
            d_model=512; patch_len=24; stride=24; graph_hidden_dim=32 ;;
        720)
            d_model=512; patch_len=16; stride=8; graph_hidden_dim=32 ;;
        *)
            echo "Unsupported horizon: $horizon (expected 96, 192, 336, or 720)" >&2
            return 2 ;;
    esac

    local cache="checkpoints/graph_spectral/ETTh1/horizon_${horizon}"
    if [[ ! -f "$cache/metadata.json" || ! -f "$cache/arrays.npz" ]]; then
        echo "Missing ETTh1 graph cache: $cache" >&2
        echo "Build it first with scripts/SEER_script/ETTh1/SEER_graphy.sh" >&2
        return 1
    fi

    local run_id run_path params
    run_id=$(python -c 'from uuid import uuid4; print(uuid4().hex)')
    run_path="ETTh1/ETTh1_G1_GraphOnly/horizon_${horizon}/${run_id}"
    mkdir -p "logs/$run_path"

    params=$(printf '{"batch_size":64,"d_model":%s,"graph_hidden_dim":%s,"graph_spectral_cache_dir":"%s","graph_spectral_data_path":"dataset/forecasting/ETTh1.csv","graph_spectral_knn_k":10,"graph_spectral_target_channel":[-1],"graph_spectral_energy_router":false,"graph_spectral_band_mode":"fixed_index","graph_only_checkpoint":"checkpoints/%s/best.pt","pred_len":%s,"loss":"MAE","lr":0.0001,"lradj":"type3","norm":true,"num_epochs":30,"patch_len":%s,"patience":5,"seq_len":96,"stride":%s}' \
        "$d_model" "$graph_hidden_dim" "$cache" "$run_path" "$horizon" "$patch_len" "$stride")

    echo "dataset=ETTh1.csv horizon=$horizon run=$run_path"
    python -u scripts/run_benchmark.py \
        --config-path rolling_forecast_config.json \
        --data-name-list ETTh1.csv \
        --strategy-args "{\"horizon\": $horizon, \"target_channel\": {\"ETTh1.csv\": [-1], \"__default__\": null}}" \
        --model-name seer.SEERGraphOnly \
        --model-hyper-params "$params" \
        --gpus 0 --num-workers 1 --timeout 60000 --seed 2021 \
        --save-path "$run_path" > "logs/$run_path/benchmark.log" 2>&1
}

failed=0
for horizon in "${HORIZONS[@]}"; do
    if ! run_one "$horizon"; then
        echo "Failed horizon=$horizon; continue with the remaining horizons" >&2
        failed=1
    fi
done
exit "$failed"
