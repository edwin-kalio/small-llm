#!/usr/bin/env bash
# Environment setup for Small LLM training project
# Run this on a fresh DigitalOcean GPU Droplet (Ubuntu 22.04+)
# Usage: bash scripts/setup_env.sh

set -euo pipefail

echo "============================================"
echo "  Small LLM Training - Environment Setup"
echo "============================================"

# --- 1. System dependencies ---
echo "[1/7] Installing system dependencies..."
sudo apt-get update -qq
sudo apt-get install -y -qq tmux htop nvtop git-lfs

# --- 2. Install uv (fast Python package manager) ---
echo "[2/7] Installing uv..."
if ! command -v uv &> /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
fi
echo "  uv version: $(uv --version)"

# --- 3. Create Python environment ---
echo "[3/7] Creating Python environment..."
cd "$(dirname "$0")/.."
PROJECT_DIR=$(pwd)

uv init --no-readme 2>/dev/null || true
uv python install 3.11
uv venv --python 3.11

# --- 4. Install core dependencies ---
echo "[4/7] Installing core dependencies..."
uv add torch --extra-index-url https://download.pytorch.org/whl/cu121
uv add litgpt[all]
uv add wandb
uv add lm-eval
uv add datasets
uv add transformers
uv add huggingface-hub
uv add gradio
uv add matplotlib
uv add numpy
uv add tqdm
uv add rich

# --- 5. Verify GPU access ---
echo "[5/7] Verifying GPU access..."
uv run python -c "
import torch
print(f'  PyTorch version: {torch.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU: {torch.cuda.get_device_name(0)}')
    print(f'  VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')
    print(f'  BF16 support: {torch.cuda.is_bf16_supported()}')
else:
    echo '  WARNING: No GPU detected. Training will be very slow on CPU.'
"

# --- 6. Setup WandB ---
echo "[6/7] Setting up Weights & Biases..."
echo "  Run 'wandb login' with your API key to enable logging."
echo "  Get your key at: https://wandb.ai/authorize"

# --- 7. Create data directories ---
echo "[7/7] Creating data directories..."
mkdir -p data/{raw,train,val}
mkdir -p out/pretrain

echo ""
echo "============================================"
echo "  Setup complete!"
echo "============================================"
echo ""
echo "Next steps:"
echo "  1. Run 'wandb login' to configure logging"
echo "  2. Run 'uv run python scripts/prepare_data.py' to download and tokenize data"
echo "  3. Run 'uv run python scripts/train.py --config config/model_135m.yaml' for test run"
echo ""
echo "GPU budget reminder:"
echo "  - RTX 4000 Ada: \$0.76/hr (data prep + test runs)"
echo "  - L40S: \$1.57/hr (main 1B training)"
echo "  - Monitor spending at: https://cloud.digitalocean.com/billing"
