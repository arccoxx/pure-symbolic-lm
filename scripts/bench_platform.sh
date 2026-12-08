#!/bin/sh
# Run the benchmark on this machine and tag the hardware.
# Raspberry Pi:  scripts/bench_platform.sh raspberry-pi
# A dev laptop:  scripts/bench_platform.sh x86-cpu
# The tag is stored on every result row. It does not change the model.
set -eu
TAG="${1:-}"
if [ -z "$TAG" ]; then
  ARCH="$(uname -m)"
  case "$ARCH" in
    aarch64|armv7l|armv6l) TAG="arm-cpu" ;;
    x86_64) TAG="x86-cpu" ;;
    *) TAG="$ARCH" ;;
  esac
fi
export PSLM_DEVICE_TAG="$TAG"
cd "$(dirname "$0")/.."
python3 -m pslm.bench --append --device-tag "$TAG" --repeats "${PSLM_REPEATS:-3}"
python3 -m pslm.bench --check-prefix
