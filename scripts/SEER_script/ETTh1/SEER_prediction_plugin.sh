#!/usr/bin/env bash
set -euo pipefail

# Edit the horizons here, then run this script without arguments.
HORIZONS=(96 192 336 720)
PYTHON_BIN="${PYTHON_BIN:-python}"
PLUGIN_MAE_WEIGHT="${PLUGIN_MAE_WEIGHT:-0.25}"

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

if (( ${#HORIZONS[@]} == 0 )); then
    echo "Set at least one horizon in HORIZONS." >&2
    exit 2
fi
for horizon in "${HORIZONS[@]}"; do
    case "$horizon" in
        96|192|336|720) ;;
        *) echo "Unsupported ETTh1 horizon: $horizon (use 96, 192, 336, or 720)" >&2; exit 2 ;;
    esac
done

"$PYTHON_BIN" -c 'import sys; print("Python:", sys.executable, flush=True); import torch'

timestamp=$("$PYTHON_BIN" -c 'from datetime import datetime, timedelta, timezone; print(datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d_%H-%M-%S"))')
run_root="ETTh1/SEER_prediction_plugin"
mkdir -p "logs/$run_root"
run_path="$run_root/$timestamp"
suffix=0
while ! mkdir "logs/$run_path" 2>/dev/null; do
    if [[ ! -d "logs/$run_path" ]]; then
        echo "Cannot create log directory: logs/$run_path" >&2
        exit 1
    fi
    suffix=$((suffix + 1))
    run_path="$run_root/${timestamp}_$suffix"
done

run_stage() {
    local stage="$1" horizon="$2" backbone_checkpoint="$3"
    local stage_path="$run_path/horizon_$horizon/$stage"
    local params
    params=$("$PYTHON_BIN" - "$stage" "$horizon" "$stage_path" "$backbone_checkpoint" "$PLUGIN_MAE_WEIGHT" <<'PY'
import json
import sys

stage, horizon_arg, stage_path, backbone_checkpoint, mae_weight = sys.argv[1:]
horizon = int(horizon_arg)
# Match the original ETTh1 SEER.sh settings for each horizon.
variants = {
    96: (256, 8, 16, 8, 0.5, 0.0001),
    192: (256, 8, 16, 16, 0.5, 0.0001),
    336: (512, 4, 24, 24, 0.2, 0.0001),
    720: (512, 8, 16, 8, 0.2, 0.001),
}
d_model, experts, patch_len, stride, threshold, lr = variants[horizon]
params = dict(
    batch_size=64, d_ff=512, d_model=d_model, d_score=32, dropout=0,
    e_layers=1, head_dropout=0.1, pred_len=horizon, k=2, loss="MAE",
    lr=lr, lradj="type3", n_heads=16, norm=True, num_epochs=30,
    num_experts=experts, patch_len=patch_len, patience=5,
    score_threshold=threshold, seq_len=96, stride=stride,
    seer_checkpoint=f"checkpoints/{stage_path}/best.pt",
)
if stage == "plugin":
    params.update(
        graph_spectral_enabled=True, graph_spectral_placement="prediction",
        graph_spectral_backbone_checkpoint=backbone_checkpoint,
        graph_prediction_patch_len=(horizon + 15) // 16,
        graph_spectral_band_mode="learnable_soft", loss="MSE_MAE", loss_mae_weight=float(mae_weight),
    )
print(json.dumps(params))
PY
)
    mkdir -p "logs/$stage_path"
    echo "run=$stage_path"
    "$PYTHON_BIN" -u scripts/run_benchmark.py \
        --config-path rolling_forecast_config.json \
        --data-name-list ETTh1.csv --strategy-args "{\"horizon\": $horizon}" \
        --model-name seer.SEER --model-hyper-params "$params" \
        --gpus 0 --num-workers 1 --timeout 60000 --save-path "$stage_path" \
        2>&1 | tee "logs/$stage_path/benchmark.log"
}

for horizon in "${HORIZONS[@]}"; do
    backbone_checkpoint="checkpoints/$run_path/horizon_$horizon/backbone/best.pt"
    run_stage backbone "$horizon" "$backbone_checkpoint"
    if [[ ! -s "$backbone_checkpoint" ]]; then
        echo "Missing backbone checkpoint: $backbone_checkpoint" >&2
        exit 1
    fi
    run_stage plugin "$horizon" "$backbone_checkpoint"
done
