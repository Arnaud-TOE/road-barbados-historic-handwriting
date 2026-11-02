#!/usr/bin/env bash
# Training of every model of the final submission from the competition data only (GPU).
# Reads configs/env.sh (TRAIN_MEMBERS, GPU, paths, STACKMIX_LINES, SEED) and configs/train/<member>.json (all
# hyper-parameters). Order:
#   ppocr     PP-OCRv6 medium (kraken) fine-tuned on folds 1-4         -> models_trained/ppocr/model_final.safetensors
#   stackmix  10 000 synthetic lines from word crops of folds 1-4      -> outputs/stackmix_f0/ (for sm4b)
#   fin_e2 fin_e4 fin_9b e5 e6 e3 qvl e2x3 sm4b q27 q3vl q25vl          -> models_trained/<member>/ (q27 also -> q27e0/)
# The trained weights go to models_trained/<member>/ ($TRAINED_MODELS_DIR): the downloaded competition weights in models/
# stay untouched, so run_inference.sh still reproduces the scored submission; to predict with the retrained weights:
#   MODELS_DIR=$PWD/models_trained bash run_inference.sh
# Usage:
#   bash run_training.sh                 every member of TRAIN_MEMBERS (about 20 h on one RTX 4090; see README)
#   bash run_training.sh sm4b q3vl       only these members
#   SMOKE=1 bash run_training.sh         quick check of every training path (64 lines, 1 epoch; outputs/smoke/ only)
set -euo pipefail
cd "$(dirname "$0")"
source configs/env.sh
source utils/common.sh
mkdir -p "$LOG_DIR" "$TRAINED_MODELS_DIR"
MAIN_LOG="$LOG_DIR/run_training.log"
trap_errors
export CUDA_VISIBLE_DEVICES="${TRAIN_GPUS:-$GPU}"   # TRAIN_GPUS=0,1 gives fin_9b / e6 the 2-GPU layer split they used
[ -x "$VENV_VLM/bin/python" ] && [ -x "$VENV_PPOCR/bin/python" ] || die "environments missing: run bash install.sh first"
[ -s "$DATA_DIR/folds.csv" ] || run_step "folds" "$LOG_DIR/make_folds.log" ppocr_python scripts/make_folds.py

SMOKE=${SMOKE:-0}
TRAIN_ROOT="$OUT_DIR/train"
[ "$SMOKE" = 1 ] && TRAIN_ROOT="$OUT_DIR/smoke"
STACKMIX_DIR="$OUT_DIR/stackmix_f0"           # = extra_train_csv of configs/train/sm4b.json
[ "$SMOKE" = 1 ] && STACKMIX_DIR="$OUT_DIR/smoke/stackmix_f0"
members=${*:-$TRAIN_MEMBERS}
log "training (SMOKE=$SMOKE): $members"

for m in $members; do
  case $m in
    ppocr)
      over="{\"out_dir\": \"$TRAIN_ROOT/ppocr\"}"
      [ "$SMOKE" = 1 ] && over="{\"out_dir\": \"$TRAIN_ROOT/ppocr\", \"max_train\": 64, \"epochs\": 1}"
      CFG_JSON="$over" run_step "train ppocr" "$LOG_DIR/train_ppocr.log" ppocr_python scripts/train_ppocr.py configs/train/ppocr.json
      if [ "$SMOKE" != 1 ]; then
        mkdir -p "$TRAINED_MODELS_DIR/ppocr"
        cp "$TRAIN_ROOT/ppocr/model_final.safetensors" "$TRAINED_MODELS_DIR/ppocr/model_final.safetensors"
      fi ;;
    stackmix)  # word alignment with the PP-OCRv6 fine-tuned on folds 1-4: the retrained one if present, else the provided one
      PPOCR="$TRAINED_MODELS_DIR/ppocr/model_final.safetensors"
      [ -s "$PPOCR" ] || PPOCR="$MODELS_DIR/ppocr/model_final.safetensors"
      require_file "$PPOCR" "(train ppocr first)"
      mkdir -p "$STACKMIX_DIR"
      n=$STACKMIX_LINES; limit=""
      [ "$SMOKE" = 1 ] && { n=40; limit=300; }
      LIMIT=$limit run_step "StackMix word alignment" "$LOG_DIR/stackmix_align.log" \
        ppocr_python scripts/word_align.py "$PPOCR" "$STACKMIX_DIR/words.csv" cuda:0
      run_step "StackMix synthetic lines" "$LOG_DIR/stackmix_render.log" \
        ppocr_python scripts/stackmix.py "$STACKMIX_DIR/words.csv" "$STACKMIX_DIR" "$n" 0 "$SEED" ;;
    *)
      require_file "configs/train/$m.json"
      over="{\"out_dir\": \"$TRAIN_ROOT/$m\"}"
      if [ "$SMOKE" = 1 ]; then
        over="{\"out_dir\": \"$TRAIN_ROOT/$m\", \"max_train\": 64, \"epochs\": 1, \"val_fold\": -1, \"predict_test\": false, \"final_nbest\": false"
        [ "$m" = sm4b ] && over="$over, \"extra_train_csv\": \"$STACKMIX_DIR/synth.csv\", \"extra_per_epoch\": 16"
        over="$over}"
      fi
      [ "$m" = sm4b ] && require_file "$STACKMIX_DIR/synth.csv" "(run the stackmix step first)"
      CFG_JSON="$over" run_step "train $m" "$LOG_DIR/train_$m.log" vlm_python scripts/train_vlm.py "configs/train/$m.json"
      if [ "$SMOKE" != 1 ]; then
        mkdir -p "$TRAINED_MODELS_DIR/$m"
        cp -r "$TRAIN_ROOT/$m/adapter/." "$TRAINED_MODELS_DIR/$m/"
        if [ "$m" = q27 ]; then  # the epoch-0 checkpoint of the 27B run is a separate ensemble member
          mkdir -p "$TRAINED_MODELS_DIR/q27e0"
          cp -r "$TRAIN_ROOT/q27/adapter_ep0/." "$TRAINED_MODELS_DIR/q27e0/"
        fi
        log "$m: weights -> ${TRAINED_MODELS_DIR#$PWD/}/$m"
      fi ;;
  esac
done
log "training finished. Predictions with these weights: MODELS_DIR=$TRAINED_MODELS_DIR bash run_inference.sh"
