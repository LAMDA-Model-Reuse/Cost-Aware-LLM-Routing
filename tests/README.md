# 测试范围

| 目录 | 检查内容 | 环境 |
|---|---|---|
| `evaluation/` | 当前包的数学接口、无损分配记录、并集 AUC、成本倍率、P/B/G 计时、两种编码器的 suite、图表和恢复执行 | `.[paper]`，不需要 PyTorch |
| `training/` | 八个预测器与历史训练路径的一致性、冻结特征导出、checkpoint 回读、训练输入完整性 | `.[paper,legacy]` |
| `compatibility/` | 通用路由器、其他 benchmark、编码器及数据生成接口的回归检查 | `.[paper,legacy,generate]` |

从仓库根目录运行：

```bash
# 当前评估包；全部使用小型离线数据。
python -m unittest discover -s tests/evaluation -v

# 全部测试；-t . 让 fixture 与被测模块使用一致的包名。
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  python -m unittest discover -s tests -t . -v
```

`evaluation/` 可复制到仓库外，用已安装 wheel 单独运行；CI 会确认这个环境没有 PyTorch。`compatibility/` 测试也保护仍然保留的 `main.py`、数据加载器与编码器，因此不能因为它们不属于论文实验就直接删除。

旧交集 AUC、废弃参数诊断和 bootstrap 流程的专属测试已删除。成本缩放与 PIR 检查改为直接调用包内实现；计时测试改为运行当前 `benchmark_study`；Qwen USD12/energy16 混用检查已迁移到当前 suite 的输入检查；整数求解穷举和独立 LP 对照继续保留。

P/B/G 指标的逐请求手算对照已合入 `evaluation/test_framework_core.py`，直接检验当前指标接口，不再依赖已删除的旧协议包装模块。

这些小型测试不是 160 次真实实验的复现记录。真实产物验收分别运行 `experiments/verify_retraining.py`、`verify_acceptance.py` 和 `verify_paper_reference.py`，参数见[中文复现说明](../docs/reproducibility_zh.md#验收与发布)。
