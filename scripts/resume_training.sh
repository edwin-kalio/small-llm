#!/usr/bin/env bash
# Auto-resume training from the latest checkpoint.
# Designed to run inside tmux on a DigitalOcean GPU droplet.
#
# Usage:
#   bash scripts/resume_training.sh config/model_1b.yaml
#
# This script:
# 1. Finds the latest checkpoint in the output directory
# 2. Resumes training from that checkpoint
# 3. Automatically retries on transient failures (up to 3 times)
# 4. Logs everything to a timestamped log file

set -euo pipefail

CONFIG="${1:-config/model_1b.yaml}"
MAX_RETRIES=3
RETRY_DELAY=30  # seconds

# Extract output directory from config
OUT_DIR=$(python3 -c "
import yaml
with open('${CONFIG}') as f:
    print(yaml.safe_load(f).get('out_dir', 'out/pretrain/smollm-1b'))
" 2>/dev/null || echo "out/pretrain/smollm-1b")

LOG_DIR="logs"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/training_$(date +%Y%m%d_%H%M%S).log"

echo "============================================" | tee -a "$LOG_FILE"
echo "  Resume Training Script" | tee -a "$LOG_FILE"
echo "  Config: ${CONFIG}" | tee -a "$LOG_FILE"
echo "  Output: ${OUT_DIR}" | tee -a "$LOG_FILE"
echo "  Log: ${LOG_FILE}" | tee -a "$LOG_FILE"
echo "  Started: $(date)" | tee -a "$LOG_FILE"
echo "============================================" | tee -a "$LOG_FILE"

# Check for existing checkpoints
if [ -d "$OUT_DIR" ]; then
    LATEST=$(ls -d "${OUT_DIR}"/step-* 2>/dev/null | sort -V | tail -1 || true)
    if [ -n "$LATEST" ]; then
        echo "Found checkpoint: $LATEST" | tee -a "$LOG_FILE"
        echo "Resuming from this checkpoint..." | tee -a "$LOG_FILE"
    else
        echo "No checkpoints found. Starting fresh." | tee -a "$LOG_FILE"
    fi
else
    echo "No output directory yet. Starting fresh." | tee -a "$LOG_FILE"
fi

# Training loop with retry logic
attempt=0
while [ $attempt -lt $MAX_RETRIES ]; do
    attempt=$((attempt + 1))
    echo "" | tee -a "$LOG_FILE"
    echo "[Attempt ${attempt}/${MAX_RETRIES}] Starting training at $(date)" | tee -a "$LOG_FILE"

    # Run training
    if uv run python scripts/train.py \
        --config "$CONFIG" \
        --resume auto \
        2>&1 | tee -a "$LOG_FILE"; then
        echo "" | tee -a "$LOG_FILE"
        echo "Training completed successfully at $(date)!" | tee -a "$LOG_FILE"
        exit 0
    fi

    EXIT_CODE=$?
    echo "" | tee -a "$LOG_FILE"
    echo "Training failed with exit code $EXIT_CODE at $(date)" | tee -a "$LOG_FILE"

    if [ $attempt -lt $MAX_RETRIES ]; then
        echo "Retrying in ${RETRY_DELAY}s..." | tee -a "$LOG_FILE"
        sleep "$RETRY_DELAY"
    fi
done

echo "" | tee -a "$LOG_FILE"
echo "All ${MAX_RETRIES} attempts failed. Check logs: ${LOG_FILE}" | tee -a "$LOG_FILE"
echo "Manual intervention needed. Common fixes:" | tee -a "$LOG_FILE"
echo "  - OOM: reduce micro_batch_size in config" | tee -a "$LOG_FILE"
echo "  - NaN: reduce learning rate or increase warmup steps" | tee -a "$LOG_FILE"
echo "  - Disk full: clean old checkpoints" | tee -a "$LOG_FILE"
exit 1
