#!/usr/bin/env bash
set -euo pipefail

# Uses the installed package; paths are relative to the caller's directory.
# Usage: ./reproduce.sh quick|full|minilm|qwen3 DATA_ROOT NEW_OUTPUT_ROOT
mode=${1:-quick}
data_root=${2:-results/frozen/portable_studies}
output_root=${3:-results/reproduced/paper_reproduction}
orbit_python=${ORBIT_PYTHON:-python3}
exec "$orbit_python" -m orbit_routing reproduce --suite "$mode" --data "$data_root" --output "$output_root"
