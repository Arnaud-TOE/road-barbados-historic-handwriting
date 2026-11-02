# Shell helpers shared by install.sh, download_weights.sh, run_training.sh and run_inference.sh.
# Every step is logged with a timestamp to the console and to $LOG_DIR/<script>.log; any error stops the run
# (set -euo pipefail in the callers) and prints the step that failed.

log() { echo "[$(date '+%F %T')] $*" | tee -a "${MAIN_LOG:-/dev/null}"; }

die() { log "ERROR: $*"; exit 1; }

trap_errors() {  # report the failing command and line, then exit
  trap 'rc=$?; log "ERROR: command failed (exit $rc) at line $LINENO: $BASH_COMMAND"; exit $rc' ERR
}

# run_step <name> <log file> <command...>: runs the command, output to its own log, reports the duration.
run_step() {
  local name=$1 logf=$2; shift 2
  local t0=$SECONDS
  log "START $name  (log: ${logf#$PWD/})"
  if ! "$@" > "$logf" 2>&1; then
    tail -n 30 "$logf" | sed 's/^/    | /'
    die "$name failed, see ${logf#$PWD/}"
  fi
  log "DONE  $name in $(( (SECONDS - t0) / 60 )) min $(( (SECONDS - t0) % 60 )) s"
}

require_file() { [ -s "$1" ] || die "missing file: ${1#$PWD/} ${2:-}"; }

md5_of() { md5sum "$1" | cut -d' ' -f1; }

# Python of each environment, with its bin/ first on PATH (the kraken / ketos command-line tools live there)
vlm_python() { PATH="$VENV_VLM/bin:$PATH" "$VENV_VLM/bin/python" "$@"; }
ppocr_python() { PATH="$VENV_PPOCR/bin:$PATH" "$VENV_PPOCR/bin/python" "$@"; }
