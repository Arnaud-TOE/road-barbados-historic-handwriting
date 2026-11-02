#!/usr/bin/env bash
# Downloads the trained weights of the final submission from the public Google Drive folder
#   https://drive.google.com/drive/folders/1CILAtB5sGlBKFI2p3x2nOhOXYlG9e3rc   (no account or access request needed)
# One tar archive per model (configs/weights.tsv: archive, size in bytes, MD5, Drive file id). Each archive is checked
# (size + MD5) and extracted at the package root, into models/<member>/. Members whose weights are already present
# (for instance produced by run_training.sh) are skipped.
# Usage: bash download_weights.sh [member ...]          (default: all 14 archives)
# Manual alternative: download the archives from the folder above into models/_download/ and re-run this script.
set -euo pipefail
cd "$(dirname "$0")"
source configs/env.sh
source utils/common.sh
mkdir -p "$LOG_DIR" "$MODELS_DIR/_download"
MAIN_LOG="$LOG_DIR/download_weights.log"
trap_errors

present() {  # weights of a member already extracted?
  case $1 in
    ppocr) [ -s "$MODELS_DIR/ppocr/model_final.safetensors" ] ;;
    *) [ -s "$MODELS_DIR/$1/adapter_config.json" ] && [ -s "$MODELS_DIR/$1/adapter_model.safetensors" ] ;;
  esac
}

fetch() {  # fetch <drive id> <dest>: public Drive file, large-file confirmation included
  curl -L --fail --retry 3 --retry-delay 5 -o "$2" \
    "https://drive.usercontent.google.com/download?id=$1&export=download&confirm=t"
}

wanted=" ${*:-$(cut -f1 "$WEIGHTS_TABLE" | grep -v '^#' | sed 's/\.tar$//' | tr '\n' ' ')} "
while IFS=$'\t' read -r archive size md5 drive_id; do
  [[ "$archive" == \#* || -z "$archive" ]] && continue
  member=${archive%.tar}
  [[ "$wanted" == *" $member "* ]] || continue
  if present "$member"; then log "$member: weights present in models/$member, skipped"; continue; fi
  dest="$MODELS_DIR/_download/$archive"
  if [ ! -s "$dest" ] || [ "$(stat -c %s "$dest")" != "$size" ]; then
    [ -n "$drive_id" ] && [ "$drive_id" != "-" ] || die "no Drive id for $archive in configs/weights.tsv: download it manually from $WEIGHTS_FOLDER_URL into models/_download/"
    log "$member: downloading $archive ($((size / 1048576)) MB)"
    fetch "$drive_id" "$dest" >> "$MAIN_LOG" 2>&1 || die "download of $archive failed: get it manually from $WEIGHTS_FOLDER_URL into models/_download/"
  fi
  [ "$(stat -c %s "$dest")" = "$size" ] || die "$archive: size $(stat -c %s "$dest") instead of $size (incomplete download or Drive quota page)"
  [ "$(md5_of "$dest")" = "$md5" ] || die "$archive: MD5 mismatch (corrupted download)"
  tar -xf "$dest" -C "$PWD"
  present "$member" || die "$archive did not contain the expected files for models/$member"
  log "$member: OK (MD5 $md5) -> models/$member"
done < "$WEIGHTS_TABLE"
log "weights ready in models/"
