#!/usr/bin/env bash
# Inference of the final submission (sub14) from the trained weights. Nothing is trained here.
#   Stage A (GPU): Test predictions of every recogniser from its trained weights (models/<member>):
#                  13 LoRA-fine-tuned VLMs, PP-OCRv6, and 5 joint VLM + CTC decoders -> outputs/predictions/<member>/
#   Stage B (CPU): candidate pool -> MBR + CTC selection with word-level hybrid search -> near-tie rule
#                  -> outputs/submission/final_submission.csv
# Usage:
#   bash run_inference.sh                            stage A + stage B (downloads the missing weights first)
#   bash run_inference.sh --competition-predictions  stage B only, on the per-model Test predictions shipped in
#                                                    outputs/competition_predictions/ (the exact files behind the scored
#                                                    submission; reproduces it byte for byte; CPU only, ~20 min)
#   bash run_inference.sh --stage-a-only             stage A only (e.g. INFER_MEMBERS="q27 joint_q27" on another GPU)
#   bash run_inference.sh --stage-b-only             stage B only, on outputs/predictions/ (after stage A)
# Settings: configs/env.sh (GPU, INFER_MEMBERS, ENSEMBLE_WORKERS), configs/infer/<member>.json, configs/ensemble.json.
set -euo pipefail
cd "$(dirname "$0")"
source configs/env.sh
source utils/common.sh
mkdir -p "$LOG_DIR" "$OUT_DIR/submission" "$OUT_DIR/ensemble"
MAIN_LOG="$LOG_DIR/run_inference.log"
trap_errors
export CUDA_VISIBLE_DEVICES="$GPU"
MODE=${1:-full}
case $MODE in full | --competition-predictions | --stage-a-only | --stage-b-only) ;; *) die "unknown option $MODE" ;; esac
[ -x "$VENV_VLM/bin/python" ] && [ -x "$VENV_PPOCR/bin/python" ] || die "environments missing: run bash install.sh first"
[ -s "$DATA_DIR/folds.csv" ] || run_step "folds" "$LOG_DIR/make_folds.log" ppocr_python scripts/make_folds.py

PRED_DIR="$OUT_DIR/predictions"
[ "$MODE" = --competition-predictions ] && PRED_DIR="$OUT_DIR/competition_predictions"

# ---------------- stage A: Test predictions of every recogniser (GPU) ----------------
if [ "$MODE" = full ] || [ "$MODE" = --stage-a-only ]; then
  needed=$(for m in $INFER_MEMBERS; do echo "${m#joint_}"; done | sort -u | tr '\n' ' ')
  if [ "$MODELS_DIR" = "$PWD/models" ]; then
    bash download_weights.sh $needed     # competition weights from the public Drive folder (missing ones only)
  else
    log "weights from ${MODELS_DIR} (e.g. retrained by run_training.sh): no download"
    for m in $needed; do
      [ -s "$MODELS_DIR/$m/adapter_config.json" ] || [ -s "$MODELS_DIR/$m/model_final.safetensors" ] || die "no weights for $m in $MODELS_DIR"
    done
  fi
  log "stage A: Test predictions of: $INFER_MEMBERS"
  for m in $INFER_MEMBERS; do
    case $m in
      ppocr)
        run_step "$m" "$LOG_DIR/infer_$m.log" ppocr_python scripts/predict_ppocr.py \
          "$MODELS_DIR/ppocr/model_final.safetensors" "$PRED_DIR/ppocr" cuda:0 ;;
      joint_*)
        [ -s "$OUT_DIR/ctc/ctc_post_test.npz" ] || \
          run_step "PP-OCRv6 CTC posteriors" "$LOG_DIR/dump_ctc.log" ppocr_python scripts/dump_ctc.py "$OUT_DIR/ctc"
        run_step "$m" "$LOG_DIR/infer_$m.log" vlm_python scripts/infer_vlm.py "configs/infer/$m.json" ;;
      e3 | sm4b | q27 | q27e0)
        run_step "$m" "$LOG_DIR/infer_$m.log" vlm_python scripts/infer_vlm.py "configs/infer/$m.json" ;;
      *)  # members whose competition Test file came from the end of their training run: same prediction code
        run_step "$m" "$LOG_DIR/infer_$m.log" vlm_python scripts/train_vlm.py "configs/infer/$m.json" ;;
    esac
  done
  ppocr_python scripts/compare_predictions.py "$PRED_DIR" "$OUT_DIR/competition_predictions" \
    | tee "$LOG_DIR/compare_predictions.log" | tee -a "$MAIN_LOG"
fi

# ---------------- stage B: ensemble (CPU) ----------------
if [ "$MODE" != --stage-a-only ]; then
  log "stage B: ensemble on ${PRED_DIR#$PWD/}"
  run_step "candidate pool" "$LOG_DIR/ensemble_pool.log" \
    ppocr_python scripts/build_pool.py "$PRED_DIR" "$OUT_DIR/ensemble/pool_test.csv"
  run_step "selection + word-level hybrid search" "$LOG_DIR/ensemble_hybrid.log" \
    ppocr_python scripts/select_hybrid.py "$PRED_DIR" "$OUT_DIR/ensemble/pool_test.csv" "$OUT_DIR/ensemble" "$ENSEMBLE_WORKERS"
  run_step "near-tie rule" "$LOG_DIR/ensemble_near_tie.log" \
    ppocr_python scripts/near_tie.py "$PRED_DIR" "$OUT_DIR/ensemble/pool_test.csv" "$OUT_DIR/ensemble/sub09_test.csv" "$SUBMISSION" "$ENSEMBLE_WORKERS"
  tail -n 1 "$LOG_DIR/ensemble_near_tie.log" | tee -a "$MAIN_LOG"
  ppocr_python scripts/compare_submissions.py "$SUBMISSION" docs/scored_submission/sub14_tie_joint_neartie.csv | tee -a "$MAIN_LOG"
  log "final submission: ${SUBMISSION#$PWD/} (MD5 $(md5_of "$SUBMISSION"))"
fi
