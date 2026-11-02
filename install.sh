#!/usr/bin/env bash
# Installs everything needed by run_training.sh and run_inference.sh, from the package root, without sudo:
#   1. uv (fast Python package manager, https://docs.astral.sh/uv/) if it is not installed yet;
#   2. two Python 3.12 virtual environments with the pinned versions of the competition runs:
#        .venv_vlm   <- requirements.txt        (torch 2.10 cu128, transformers 5.17, peft 0.21, flash-linear-attention,
#                                                 bitsandbytes: VLM fine-tuning and inference)
#        .venv_ppocr <- requirements-ppocr.txt  (kraken 7.1.1 for PP-OCRv6, CPU ensemble steps)
#      (kraken pins its own dependency versions, hence a separate environment);
#   3. checks: imports, CUDA visible, data present.
# Requirements: Linux x86_64, NVIDIA driver for CUDA 12.8 (>= 570), curl, ~15 GB disk for the environments.
# Usage: bash install.sh
set -euo pipefail
cd "$(dirname "$0")"
source configs/env.sh
source utils/common.sh
mkdir -p "$LOG_DIR"
MAIN_LOG="$LOG_DIR/install.log"
trap_errors

# ---- 1. uv ----
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv > /dev/null 2>&1; then
  log "uv not found: installing it in ~/.local/bin"
  if ! curl -LsSf https://astral.sh/uv/install.sh | sh > "$LOG_DIR/install_uv.log" 2>&1; then
    python3 -m pip install --user uv >> "$LOG_DIR/install_uv.log" 2>&1 || die "could not install uv (see $LOG_DIR/install_uv.log)"
  fi
fi
log "$(uv --version)"

# ---- 2. environments ----
make_env() {  # make_env <venv dir> <requirements file>
  [ -x "$1/bin/python" ] || uv venv --python "$PYTHON_VERSION" "$1"
  uv pip install --python "$1/bin/python" -r "$2" --extra-index-url "$TORCH_INDEX_URL" --index-strategy unsafe-best-match
}
run_step "environment .venv_vlm (requirements.txt)" "$LOG_DIR/install_vlm.log" make_env "$VENV_VLM" requirements.txt
run_step "environment .venv_ppocr (requirements-ppocr.txt)" "$LOG_DIR/install_ppocr.log" make_env "$VENV_PPOCR" requirements-ppocr.txt

# ---- 3. checks ----
vlm_python - << 'PY' | tee -a "$MAIN_LOG"
import sys, torch, transformers, peft, accelerate, bitsandbytes, fla
print(f"vlm env: python {sys.version.split()[0]} | torch {torch.__version__} (CUDA {torch.version.cuda}) | "
      f"transformers {transformers.__version__} | peft {peft.__version__} | accelerate {accelerate.__version__} | "
      f"bitsandbytes {bitsandbytes.__version__} | fla {fla.__version__}")
n = torch.cuda.device_count()
print("GPUs:", [f"{torch.cuda.get_device_name(i)} {torch.cuda.get_device_properties(i).total_memory / 2**30:.0f} GB" for i in range(n)])
if n == 0:
    print("WARNING: no CUDA GPU visible - run_inference.sh --competition-predictions still works (CPU only)")
PY
ppocr_python - << 'PY' | tee -a "$MAIN_LOG"
import importlib.metadata as md, sys, torch, kraken, pandas, rapidfuzz
print(f"ppocr env: python {sys.version.split()[0]} | kraken {md.version('kraken')} | torch {torch.__version__} | "
      f"pandas {pandas.__version__} | rapidfuzz {rapidfuzz.__version__}")
PY
command -v kraken > /dev/null || [ -x "$VENV_PPOCR/bin/kraken" ] || die "kraken command-line tool missing in .venv_ppocr"
require_file "$DATA_DIR/Train.csv"
require_file "$DATA_DIR/Test.csv"
n_img=$(ls "$IMG_DIR" | grep -c '\.jpg$' || true)
[ "$n_img" -eq 5472 ] || die "expected 5472 line images in ${IMG_DIR#$PWD/}, found $n_img"
log "install OK. Next: bash run_inference.sh   (or: bash run_training.sh, then bash run_inference.sh)"
