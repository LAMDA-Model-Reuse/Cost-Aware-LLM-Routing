# 两种编码器的复现说明

当前统一协议为 `orbit-union-v2`，默认仅四组：`usd12`、`energy16`、`qwen3_usd12`、`qwen3_energy16`。每组 8 个 Router × seeds 42–46，共 160 份预测。Cost 使用原 12 模型池；能耗和碳排放使用后来的 16 模型池。两个编码器在同一资源类型下使用完全相同的请求划分、模型顺序和真实标签。

碳排放按 400 gCO₂e/kWh 从能耗换算，即 gCO₂e = J/9000。它不增加独立训练组数；能耗和碳排放的路由耗时分别测量。

## 入口与层次

依赖统一由 `pyproject.toml` 声明，`constraints.txt` 保存已验证的 Python 3.10/Linux CPU 版本。评估和重训使用同一份版本约束，通过安装选项选择功能：

```bash
python -m pip install -c constraints.txt '.[paper]'
./reproduce.sh quick /path/to/portable_studies /path/to/new_quick
./reproduce.sh full /path/to/portable_studies /path/to/new_full
```

`quick` 重放四组全部种子的 P/B/G 与 Oracle、生成主要指标、图表和逐图 Excel/CSV。`full` 另外执行四组 cost-rescaling，随后串行执行 Cost/能耗/碳排放共六组计时。每组汇总表的耗时位于倍率实验之后。结果在新目录生成，包含任务状态及哈希；不会静默覆盖冻结结果。

第二层复现是从冻结特征重新训练八个 Router：

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -c constraints.txt '.[paper,train]'
orbit-eval train-suite --suite full --data /path/to/portable_studies --output /path/to/new_training
```

`.[paper]` 只安装评估与作图依赖；`.[paper,train]` 额外安装训练依赖。旧编码器及研究脚本使用 `.[paper,legacy]`，数据生成工具使用 `.[generate]`。其他平台可省略 `-c constraints.txt` 安装兼容版本，但不再对应已验收的锁定环境。

这一步同时覆盖 MiniLM 与 Qwen，不重新调用模型 API，也不重新下载 encoder。全部训练配置、特征、标签、描述和原始未截断成本预测均保留。Qwen 的 71 条超长 Cost 文本采用逐块归一化、按块 token 数加权汇总、再 L2 归一化，覆盖全文；能耗文本无需分块。MiniLM 的上游 revision 未记录，保留原始截断方式和冻结特征，不声称可从未锁定的模型下载逐位重建特征。

## 四层数据

1. Ground truth：请求、模型身份，训练／验证／测试划分，真实 quality/cost，单位和来源。
2. Predictions：四组全部 160 个方法–seed 的 quality、clipped cost、raw cost 预测及冻结训练特征。
3. Routing：每个参数点、指标、预算可行性、整数质量差证书、可无损恢复的模型选择。
4. Source data：每张图的坐标、逐 seed 数值、均值与样本标准差，以及 CSV/Excel 和图表映射。

路径见 `results/catalog.json` 和 `results/README.md`。批准的原报告冻结于 `results/frozen/paper_union_v2`；全新环境重算位于 `results/reproduced/paper_union_v2`。耗时依硬件和运行负载变化，重测值单独标注，不替换此前确认的测量。

## 统计规则

每个 seed、每个场景取八个 Router 与 Oracle 的实际成本并集区间。左侧无观测区间记 0，右侧延续末点；折线作线性积分，Frontier 作累计最高质量的阶梯积分。先算每个 seed，再汇总五 seed 均值 ± 样本标准差。PIR 对固定均匀 α 分布积分，不需要曲线共同区间。

主表同成本点平均质量；完整 λ 前沿倍率实验取同成本点最大质量。P 主表使用原始 150 个 λ 点，不能与完整前沿数值混称。G 保留批准报告中的容差：MiniLM Cost 为 1/7468，Qwen Cost 为 8e-5，能耗均为 1/1759。计时实验统一使用 1/N。

耗时是**毫秒／参数点／整个测试批次**，包括路由预处理、求解和完整 float64 one-hot 输出；不含文本编码、预测模型推理、网格构造、指标计算、校验和 I/O。单 CPU、单线程，50 点，预热 1 次、6 种 P/B/G 顺序各测一次，每个 seed 内先平均，再算五 seed 的均值和标准差。

## 验收与发布

`experiments/verify_acceptance.py` 检查数值回放，`verify_retraining.py` 逐元素比较重训预测，`verify_paper_reference.py` 对照批准报告。`prepare_release.py` 在当前验收通过后生成独立的源码、数据、结果、验收包与 wheel。本地清理记录 `results/cleanup_union_v2.json` 已由 Git 忽略；它不参与复现，旧交集或错误模型池结果也不混入当前目录。

```bash
# 验证完整评估产物；DATA 必须是本次评估实际读取的预测目录。
python experiments/verify_acceptance.py --suite full \
  --data /path/to/evaluation_inputs --results /path/to/new_full_output \
  --output /path/to/validation/full_acceptance.json

# 在训练环境中逐元素比较新旧预测。
python experiments/verify_retraining.py --suite full \
  --data /path/to/portable_studies --retrained /path/to/new_training \
  --output /path/to/validation/retraining_acceptance.json

# 对照批准报告中的指标、倍率实验和图表坐标。
python experiments/verify_paper_reference.py \
  --reference results/frozen/paper_union_v2 --reproduced /path/to/new_full_output \
  --output /path/to/validation/paper_reference.json
```

`verify_acceptance.py --suite full` 要求完整 `full` 输出，不能用于尚未完成的运行或 `quick` 结果。整理代码时可先选代表性方法和 seed 做端到端验证，配合接口回归；只有影响科学实现或出现差异时再扩大验证范围。

仓库尚未因本次整理而上传至组织或注册 DOI。公开前需要填写实际版本、归档地址、作者信息，并解决第三方数据再分发条件；本地可复现与已完成公开发布是两个状态。
