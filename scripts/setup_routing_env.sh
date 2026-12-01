#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
venv_dir="${ORBIT_VENV:-$PWD/.venv}"
python_bin="${ORBIT_PYTHON:-python3}"
"$python_bin" -m venv --without-pip "$venv_dir"
if ! "$venv_dir/bin/python" -m pip --version >/dev/null 2>&1; then
  bootstrap_file="$(mktemp /tmp/orbit-pip-XXXXXX.py)"
  trap 'rm -f "$bootstrap_file"' EXIT
  curl -fL https://bootstrap.pypa.io/get-pip.py -o "$bootstrap_file"
  "$venv_dir/bin/python" "$bootstrap_file"
fi
# CPU is sufficient for offline learned routers; replace this installation with
# a matching CUDA build if accelerator training is required.
"$venv_dir/bin/python" -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -c constraints.txt '.[paper,legacy]'
"$venv_dir/bin/python" -m pip check
"$venv_dir/bin/python" -m pip freeze > "$venv_dir/requirements-resolved.txt"
echo "Ready: $venv_dir/bin/python"
printf 'Activate: source %q\n' "$venv_dir/bin/activate"
