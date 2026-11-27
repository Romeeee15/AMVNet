#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# AMVNet One-Click Full Pipeline (Train -> Baselines -> Evaluate -> Visualize)
# All paths and hyperparameters are controlled centrally in configs/config.yaml.
#
# Usage:
#   bash run_all.sh              # Full pipeline: train AMVNet + baselines + eval + visualize
#   bash run_all.sh amvnet       # Train + evaluate + visualize AMVNet only (OCTA-500 & GAMMA)
#   bash run_all.sh eval         # Evaluate pre-trained checkpoints + visualize
#   bash run_all.sh visualize    # Generate bar / radar / confusion matrix plots from outputs
# ==============================================================================

MODE="${1:-all}"
CONFIG="${CONFIG:-configs/config.yaml}"

GPU_ID="$(python3 -c "import yaml; print(yaml.safe_load(open('${CONFIG}'))['experiment']['gpu_id'])")"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

echo "========================================================================"
echo "[AMVNet Pipeline] Mode=${MODE} | Config=${CONFIG} | GPU=${CUDA_VISIBLE_DEVICES}"
echo "========================================================================"

run_amvnet_train () {
  echo "[1/4] Training AMVNet on OCTA-500 (5-fold CV)..."
  python3 -u scripts/train.py --config "${CONFIG}" --dataset octa500 --protocol 5fold

  echo "[1/4] Training AMVNet on GAMMA (5-fold CV)..."
  python3 -u scripts/train.py --config "${CONFIG}" --dataset gamma --protocol 5fold
}

run_baselines_train () {
  mapfile -t MODELS < <(python3 -c "import yaml; print('\n'.join(yaml.safe_load(open('${CONFIG}'))['baselines']['models']))")
  echo "[2/4] Running forward smoke tests for all adapted open-source baselines..."
  for M in "${MODELS[@]}"; do
    python3 -u scripts/train_baselines.py --config "${CONFIG}" --dataset octa500 --model "${M}" --smoke_test
    python3 -u scripts/train_baselines.py --config "${CONFIG}" --dataset gamma --model "${M}" --smoke_test
  done

  echo "[2/4] Training adapted baselines on OCTA-500 & GAMMA..."
  for M in "${MODELS[@]}"; do
    python3 -u scripts/train_baselines.py --config "${CONFIG}" --dataset gamma --model "${M}"
    python3 -u scripts/train_baselines.py --config "${CONFIG}" --dataset octa500 --model "${M}"
  done
}

run_eval () {
  echo "[3/4] Evaluating AMVNet on OCTA-500 & GAMMA..."
  python3 -u scripts/evaluate.py --config "${CONFIG}" --dataset octa500 --protocol 5fold
  python3 -u scripts/evaluate.py --config "${CONFIG}" --dataset gamma --protocol 5fold
}

run_vis () {
  echo "[4/4] Generating summary bar charts, radar charts, and confusion matrices..."
  python3 -u scripts/visualize.py --config "${CONFIG}" --dataset octa500
  python3 -u scripts/visualize.py --config "${CONFIG}" --dataset gamma
}

case "${MODE}" in
  all)
    run_amvnet_train
    run_baselines_train
    run_eval
    run_vis
    ;;
  amvnet)
    run_amvnet_train
    run_eval
    run_vis
    ;;
  eval)
    run_eval
    run_vis
    ;;
  visualize)
    run_vis
    ;;
  *)
    echo "Unknown mode: ${MODE}. Supported modes: all | amvnet | eval | visualize"
    exit 1
    ;;
esac

echo "========================================================================"
echo "[AMVNet Pipeline] Completed successfully!"
echo "========================================================================"
