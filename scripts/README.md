# 辅助工具

当前论文复现不调用本目录中的脚本。唯一执行入口为 `orbit-eval`（或 `python -m orbit_routing`）；`reproduce.sh` 只是它的 shell 包装。

| 工作 | 实际执行代码 |
|---|---|
| 四组实验计划与执行 | [`orbit_routing/experiments/reproduction.py`](../orbit_routing/experiments/reproduction.py)、[`suites.json`](../orbit_routing/experiments/suites.json) |
| 冻结特征重训 | [`orbit_routing/experiments/training.py`](../orbit_routing/experiments/training.py)、`orbit_routing/routers/` |
| P/B/G 重放与倍率实验 | [`study.py`](../orbit_routing/experiments/study.py)、[`rescaling.py`](../orbit_routing/experiments/rescaling.py)、`orbit_routing/decision/`、`orbit_routing/metrics/` |
| 路由计时与图表 | [`timing.py`](../orbit_routing/experiments/timing.py)、`orbit_routing/plotting/` |
| 重训预测一致性验收 | [`experiments/verify_retraining.py`](../experiments/verify_retraining.py) |
| 评估产物与最终报告验收 | [`experiments/verify_acceptance.py`](../experiments/verify_acceptance.py)、[`verify_paper_reference.py`](../experiments/verify_paper_reference.py) |

## 保留的辅助入口

这些工具服务于其他仓库功能，不是论文复现的前置步骤。

| 位置 | 用途 |
|---|---|
| `setup_routing_env.sh` | 安装旧路由器兼容环境；完成后直接 source 该环境的 `bin/activate` |
| `data/download_verified_ranges.py` | 按 SHA-256 校验并断点续传外部数据 |
| `data/download_vlrouterbench.py` | VL-RouterBench 下载与安全解包 |
| `data/prepare_routing_data.py` | 通用 MiniLM/LLMRouterBench 数据准备；不保证重新编码与冻结特征逐位一致 |
| `checks/smoke_all_methods.py` | 全部已注册路由器的离线集成检查；训练测试也复用其小型 fixture |
| `checks/smoke_new_benchmarks.py` | 显式启用的真实数据小样本检查 |

从仓库根目录使用 `python scripts/<分组>/<脚本>.py --help` 查看参数。

兼容环境使用标准 venv 激活方式，无需额外包装脚本：

```bash
bash scripts/setup_routing_env.sh
source "${ORBIT_VENV:-.venv}/bin/activate"
```

可按需在 shell 中设置代理变量和 `HF_HUB_DISABLE_XET=1`。

## 已清理的旧流程

- 旧三模式、四模式、在线 G、逐 seed/pooled 报告和交集 AUC 执行入口已删除；当前统计口径以 `orbit-union-v2` 为准。
- 重复的 P/B/G 评估、倍率、计时、作图及公式包装脚本已删除，由包内实现统一承担。
- 旧 Qwen/能耗研究调度、独立碳排放训练、噪声/bootstrap 探索和一次性报告/附录生成脚本已删除；这些流程不属于当前四组论文复现。
- 错误的 USD16 示例及旧交集 AUC 使用说明已删除。当前 USD 使用 12 模型池，能耗使用 16 模型池，碳排放由能耗换算。

已批准报告、源数据、历史源码快照及验收记录仍在 `results/frozen/`。它们用于追溯历史，不作为当前执行入口。安装与复现命令见[主说明](../README.md)和[中文复现说明](../docs/reproducibility_zh.md)。
