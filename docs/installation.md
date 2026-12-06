# Installation

Run commands from the repository root. The constrained environment targets **Python 3.10, Linux x86_64 and CPU execution**. Python 3.10+ is accepted by the package, but the pinned environment is the reproduction target; other Python versions and platforms have not been verified with these constraints.

The setup script requires Bash and Python; it uses `curl` if pip needs bootstrapping. Package installation requires network access. Retraining also needs Git to install the pinned SAVERouter source revision. After installation, the bundled experiments use local inputs and do not call model APIs or download encoder weights.

## Dependency profiles

Choose one profile; rerunning setup can add dependencies to the same environment:

| Command | Use |
| --- | --- |
| `bash scripts/setup_routing_env.sh eval` | Saved-prediction evaluation and energy labels |
| `bash scripts/setup_routing_env.sh paper` | Evaluation, figures, tables and complete experiment replay |
| `bash scripts/setup_routing_env.sh train` | All of the above plus predictor training |

Omitting the profile retains the full `train` installation. Activate the environment with:

```bash
source .venv/bin/activate
cost-routing-eval --help
```

`pyproject.toml` declares direct dependencies and optional groups. `constraints.txt` pins the reproduction environment; it is not a second independent dependency list. Setup installs the package, checks dependencies and saves the resolved versions inside `.venv/requirements-resolved.txt`.

`COST_ROUTING_PYTHON` selects the Python executable and `COST_ROUTING_VENV` selects the environment location. Defaults are `python3` and `.venv` at the repository root.

```bash
COST_ROUTING_PYTHON=python3.10 bash scripts/setup_routing_env.sh eval
```

Existing commands can continue to use the compatibility aliases `orbit-eval`, `ORBIT_PYTHON`, and `ORBIT_VENV`. The Python import namespace remains `orbit_routing`.

## Hardware and troubleshooting

The frozen configurations use CPUs. A GPU is not required. The Quick Start uses one saved prediction matrix; retraining and full replay need more memory and disk space for dense allocations, plots and tables. No universal minimum RAM or runtime is claimed. Runtime measurements use CPU affinity and one numerical-library thread and therefore require the Linux environment.

- **`cost-routing-eval` not found:** activate the environment used by setup. `python -m orbit_routing --help` is the equivalent module entry point.
- **Missing `ensurepip`:** use the supplied setup script, which creates a virtual environment without pip and bootstraps pip when necessary.
- **Output already exists:** choose a new output directory. Only the full reproduction orchestrator supports resuming with `--resume`; see [reproduction](reproduction.md).
- **Optional dependency missing:** install the `paper` or `train` profile as appropriate. Evaluation alone does not need Torch or an encoder.
- **Source code changed after installation:** rerun setup to reinstall the updated package, particularly before running from outside the repository.
