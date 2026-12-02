# 安装与运行

MCR 按边际成本偏好逐请求选择模型；ICR 使用逐请求成本预算；ACR 在整批平均成本预算下分配模型。三者使用相同的预测和结果数据接口，具体定义见[评估协议](framework_protocols.md)。

## 环境

Python 3.10 及以上，依赖统一在 `pyproject.toml` 中声明。`constraints.txt` 提供 Python 3.10/Linux CPU 的版本约束，其他平台可省略该约束文件。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints.txt '.[paper]'
orbit-eval demo --output outputs/demo
```

示例使用合成数据。读取预测进行评估不需要 PyTorch、编码器下载或模型 API。

## 评估已有预测

```bash
orbit-eval evaluate predictions.npz \
  --config configs/examples/evaluation.json --output outputs/evaluation
```

配置中的 `lambdas` 对应 MCR；`budgets` 对应 ICR 和 ACR。`icr_fallback` 控制没有预测可行模型时的行为，`icr_tie_break` 控制质量相同时的选择，`acr_allocation` 选择整数或分数分配。指标定义和默认策略见[评估协议](framework_protocols.md)。

## 研究套件

完整复现输入已包含在 `data/studies/`，包括四组数据、冻结特征、逐 seed 配置和参考预测。安装依赖后无需另行下载数据或编码器权重。

```bash
orbit-eval reproduce --suite full --plan
orbit-eval reproduce --suite quick --data data/studies --output outputs/reproduction
```

`quick` 运行四组研究的评估、图表和表格；`full` 额外运行成本缩放与计时。`minilm`、`qwen3` 分别选择一种编码器。`--plan` 只显示计划，不读取数据。输出目录需为新目录；同一模式版本、同一输入下的中断运行可用 `--resume` 继续。

Shell 包装入口接受同样的数据目录和输出目录：

```bash
./reproduce.sh quick data/studies outputs/reproduction
```

## 从冻结特征训练

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -c constraints.txt '.[paper,train]'
orbit-eval train-suite --suite full --data data/studies --output outputs/trained
orbit-eval reproduce --suite quick --data outputs/trained --output outputs/trained_evaluation
```

训练读取输入资产中的配置、数据划分和编码器特征。`train-study` 可用 `--methods` 和 `--seeds` 选择子集。运行时间取决于硬件和系统负载。
