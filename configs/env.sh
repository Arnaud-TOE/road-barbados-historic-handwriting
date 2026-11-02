# Central settings read by install.sh, download_weights.sh, run_training.sh and run_inference.sh.
# Every path is relative to the package root (the scripts cd there first). Values can be overridden from the
# environment, e.g.  GPU=1 bash run_inference.sh
# Model hyper-parameters live in configs/train/*.json (training) and configs/infer/*.json (Test predictions);
# the ensemble (members, weights, lambda, near-tie rule) in configs/ensemble.json.

# ---- paths ----
export DATA_DIR="${DATA_DIR:-$PWD/data}"                # Train.csv, Test.csv, folds.csv, images/
export IMG_DIR="${IMG_DIR:-$DATA_DIR/images}"
export MODELS_DIR="${MODELS_DIR:-$PWD/models}"          # weights used by run_inference.sh (downloaded = competition weights)
export TRAINED_MODELS_DIR="${TRAINED_MODELS_DIR:-$PWD/models_trained}"   # weights written by run_training.sh
export OUT_DIR="$PWD/outputs"
export LOG_DIR="$OUT_DIR/logs"
export SUBMISSION="$OUT_DIR/submission/final_submission.csv"

# ---- Python environments (created by install.sh with uv) ----
export PYTHON_VERSION="3.12"
export VENV_VLM="$PWD/.venv_vlm"        # VLM training / inference (torch 2.10 cu128, transformers 5.17, peft 0.21)
export VENV_PPOCR="$PWD/.venv_ppocr"    # PP-OCRv6 (kraken 7.1.1) + CPU ensemble steps
export TORCH_INDEX_URL="https://download.pytorch.org/whl/cu128"

# ---- hardware ----
export GPU="${GPU:-0}"                   # GPU index used by run_*.sh (CUDA_VISIBLE_DEVICES); two members can use 2 GPUs
export ENSEMBLE_WORKERS="${ENSEMBLE_WORKERS:-4}"   # CPU processes of the hybrid search (4 torch threads each)
export PYTORCH_ALLOC_CONF="expandable_segments:True"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"   # base models are downloaded here (~150 GB in total)
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0                  # deterministic set iteration order in the word-level search

# ---- weights (public Google Drive folder, no account needed) ----
export WEIGHTS_FOLDER_URL="https://drive.google.com/drive/folders/1CILAtB5sGlBKFI2p3x2nOhOXYlG9e3rc"
export WEIGHTS_TABLE="$PWD/configs/weights.tsv"        # archive name, size, MD5, Drive file id

# ---- what to run ----
# Recognisers whose Test predictions run_inference.sh computes (stage A), in this order:
export INFER_MEMBERS="${INFER_MEMBERS:-fin_e2 fin_e4 fin_9b e5 e6 e3 qvl e2x3 sm4b q27 q27e0 q3vl q25vl ppocr joint_sm4b joint_q3vl joint_q25vl joint_q27 joint_q27e0}"
# Members trained by run_training.sh, in this order (stackmix = synthetic lines for sm4b, needs ppocr first):
export TRAIN_MEMBERS="${TRAIN_MEMBERS:-ppocr stackmix fin_e2 fin_e4 fin_9b e5 e6 e3 qvl e2x3 sm4b q27 q3vl q25vl}"
export STACKMIX_LINES=10000              # synthetic lines generated for sm4b (3278 drawn per epoch)
export SEED=42
