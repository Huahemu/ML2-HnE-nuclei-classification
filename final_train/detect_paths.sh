# Source this:  . detect_paths.sh   (or: source detect_paths.sh)
# Auto-detects PY / DATA_DIR / TEST_DIR / HF_HOME + sets offline env. No manual config.
# Override anything by exporting it BEFORE sourcing (e.g. export DATA_DIR=/abs/path).
SEARCH="${SEARCH_ROOT:-/root}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

: "${PY:=$(command -v python3 2>/dev/null || command -v python 2>/dev/null || echo /root/miniconda3/bin/python)}"
[ -x "$PY" ] || PY=/root/miniconda3/bin/python

# train data = the dir that CONTAINS Class_0..Class_4 (each holding *.png), NOT under test
if [ -z "${DATA_DIR:-}" ]; then
  c0=$(find "$SEARCH" -type d -name Class_0 2>/dev/null | grep -vi test | head -1)
  [ -n "$c0" ] && DATA_DIR=$(dirname "$c0")
fi
# test = the dir holding the 61881 unlabeled images. Prefer a dir literally named
# test_shuffled (reliable); else the dir with the MOST test_NNNNN.png files.
if [ -z "${TEST_DIR:-}" ]; then
  TEST_DIR=$(find "$SEARCH" -type d -name 'test_shuffled' 2>/dev/null | head -1)
  if [ -z "$TEST_DIR" ]; then
    TEST_DIR=$(find "$SEARCH" -type f -name 'test_[0-9]*.png' 2>/dev/null \
               | sed 's#/[^/]*$##' | sort | uniq -c | sort -rn | head -1 | awk '{print $2}')
  fi
fi
# HF/timm weight cache (so timm/transformers load OFFLINE)
if [ -z "${HF_HOME:-}" ]; then
  hd=$(find "$SEARCH" -type d -name 'models--*dinov2*' 2>/dev/null | head -1)
  [ -n "$hd" ] && export HF_HOME="${hd%/hub/*}"
fi
export PY DATA_DIR TEST_DIR
