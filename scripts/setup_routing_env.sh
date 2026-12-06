#!/usr/bin/env bash
set -euo pipefail
usage() {
  echo "Usage: bash scripts/setup_routing_env.sh [eval|paper|train]"
  echo "  eval: prediction evaluation; paper: figures and reproduction; train: all dependencies (default)"
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  usage
  exit 0
fi
if (( $# > 1 )); then
  usage >&2
  exit 2
fi
profile=${1:-train}
case "$profile" in
  eval) install_target='.' ;;
  paper) install_target='.[paper]' ;;
  train) install_target='.[paper,train]' ;;
  *) usage >&2; exit 2 ;;
esac
cd "$(dirname "$0")/.."
venv_dir="${COST_ROUTING_VENV:-${ORBIT_VENV:-$PWD/.venv}}"
python_bin="${COST_ROUTING_PYTHON:-${ORBIT_PYTHON:-python3}}"
"$python_bin" -m venv --without-pip "$venv_dir"
if ! "$venv_dir/bin/python" -m pip --version >/dev/null 2>&1; then
  bootstrap_file="$(mktemp /tmp/cost-routing-pip-XXXXXX.py)"
  trap 'rm -f "$bootstrap_file"' EXIT
  curl -fL https://bootstrap.pypa.io/get-pip.py -o "$bootstrap_file"
  "$venv_dir/bin/python" "$bootstrap_file"
fi
index_args=()
if [[ $profile == train ]]; then
  # The frozen training configuration uses CPU dependencies.
  index_args=(--extra-index-url https://download.pytorch.org/whl/cpu)
fi
"$venv_dir/bin/python" -m pip install \
  "${index_args[@]}" -c constraints.txt "$install_target"
"$venv_dir/bin/python" -m pip check
"$venv_dir/bin/python" -m pip freeze > "$venv_dir/requirements-resolved.txt"
echo "Ready: $venv_dir/bin/python"
printf 'Activate: source %q\n' "$venv_dir/bin/activate"
