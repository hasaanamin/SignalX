#!/usr/bin/env bash
# Launch the SignalX demo on Linux (including Raspberry Pi OS).
set -euo pipefail
cd "$(dirname "$0")"
if [ -z "${SIGNALX_AMC_CHECKPOINT:-}" ] && [ -f output/ota_retrain/ota_only_improved/model.joblib ]; then
    export SIGNALX_AMC_CHECKPOINT="$PWD/output/ota_retrain/ota_only_improved/model.joblib"
fi
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
PYTHON=python3
[ -x .venv/bin/python ] && PYTHON=.venv/bin/python
exec "$PYTHON" -m signal_processing.ui.demo_app "$@"
