#!/usr/bin/env bash
set -euo pipefail

machine="$(uname -m)"
case "$machine" in
    aarch64|arm64) ;;
    *)
        echo "Error: this bundle requires a 64-bit ARM OS; detected: $machine" >&2
        exit 1
        ;;
esac

python_bin="${PYTHON_BIN:-python3}"
"$python_bin" -c 'import sys; assert (3, 11) <= sys.version_info[:2] < (3, 15), "Python 3.11 through 3.14 is required"'

"$python_bin" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e . --no-deps

echo
echo "Installed successfully. Run the included smoke test with:"
echo "  .venv/bin/wasatch-xd examples/acetaminophen-xs-saved.csv --model models/XM_wide_model_iter062.tflite --output examples/acetaminophen-xd.csv"
