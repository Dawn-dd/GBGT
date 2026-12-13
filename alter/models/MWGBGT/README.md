# MWGBGT 模型

当前对照方案见 [experiment_plan.md](experiment_plan.md)。运行
`python -m tools.run_mwgbgt_comparison --run` 可依次比较原配置、平均融合和全序列输入；
控制台仅输出每组最终验证结果，完整日志保存在结果目录。

本目录仅包含模型。数据读取复用 `alter.dataset.dataset_factory`，训练复用 `alter.training.Train`，通过原项目 `python -m alter` 运行。本次提交不包含早期独立实验程序和本地数据。

## 调用接口

```python
from alter.models.MWGBGT import MWGBGT
model = MWGBGT(cfg)
logits, window_weights, auxiliary = model(time_series, node_feature, sample_ids=sample_ids)
loss = classification_loss(logits, labels) + cfg.model.dec_loss_weight * model.loss(auxiliary)
```

原训练器自动调用 `fit_training_data(train_loader)`，仅用训练集拟合粒球结构统计量，包含被 drop_last 排除的训练记录，且在 mixup 之前进行。统计量随权重保存，验证/测试阶段不更新。其他模型没有该方法，不受此步骤影响。

输入 node_feature 是全序列 FC；模型只检查其尺寸，各窗口的 FC 均从窗口时间序列重新计算。自动适配 ABIDE 的 `[B,N,T]` 和 ADHD/ADNI 的 `[B,T,N]`。两轴长度相同必须设置 `model.input_layout=BNT` 或 `BTN`。

## 运行

默认 `model.constant_roi_policy=mask`，直接使用原始数据，保留所有记录（也不会去重）：

```bash
WANDB_MODE=disabled python -m alter model=mwgbgt dataset=ABIDE dataset.path=alter/abide.npy seed=0 preprocess.continus=false
```

各窗口独立检测方差小于 `1e-6` 的 ROI，相关矩阵对应行列置零并保留有效性掩码。粒球仅在有效 ROI 上构建；无效 ROI 不进入注意力、DEC 聚合与聚类损失。粒球比例以有效 ROI 数作为分母，统计量仅在有有效 ROI 的训练窗口上拟合。DEC 的固定尺寸输入使用零占位，不改变 ROI 特征坐标。有效 ROI 的数量和窗口有效性可从 `return_features=True` 返回值获取。

整窗均无效时，窗口表征为零，融合权重为零；某条记录的所有窗口均无效时，保留该记录并使用零融合表征输入分类头，相当于依赖学到的偏置而非脑网络证据。训练日志记录受掩码影响的记录数和整窗无效数。NaN/Inf 仍报错，不使用恒定 ROI 掩码替代非有限值修复。原始数据中的重复记录也被保留，因此保留样本数量不等于消除了受试者或重复记录跨集合的风险。

若希望每轮使用所有训练记录（原 loader 默认 drop_last=true），启动时追加 `dataset.drop_last=false`。这与模型是否排除记录是两件事。

可选严格模式为 `model.constant_roi_policy=error`。若采用严格模式并遇到 `Constant ROI inside a window`，可选择下面的清洗方案；该方案会减少记录数，不是默认保留样本方案：

```bash
python tools/prepare_mwgbgt_dataset.py --input alter/abide.npy --output alter/abide_mw_qc.npy
WANDB_MODE=disabled python -m alter model=mwgbgt dataset=ABIDE dataset.path=alter/abide_mw_qc.npy seed=0 preprocess.continus=false
```

清洗不会修改原文件或删去个别 ROI；它排除含无效窗口的整条记录、完全重复记录及冲突标签组，并在输出旁保存 `.audit.csv` 和 `.report.json`。默认统一检查窗口比例 0.4/0.5/0.6、每种 3 个窗口。所有对照实验必须使用同一份清洗数据；变更窗口方案时需要重新检查。ADHD/ADNI 原始文件为 STN 时加 `--layout STN`。NPY 含 Python 字典，只加载可信的本地数据。

首次使用时，在项目根目录安装依赖，将三个原始文件 `abide.npy`、`ADHD.npy`、`ADNI_Multiclass.npy` 放在 `alter` 目录，然后进行质量检查和格式转换：

```powershell
python -m pip install -r requirements-mwgbgt.txt
python MW-GBGT/prepare_local_data.py
python tools/export_mwgbgt_data.py
```

上述脚本不覆盖已有输出；已经生成数据的机器无需重复执行。质量检查保留逐行审计记录，格式转换保留原始站点信息和记录索引。数据及训练权重不上传 Git。模型接口测试命令为 `python -m pytest tests/test_mwgbgt_models.py -q`；未提供本地清洗数据时，三个真实数据测试会跳过。

训练命令：

```powershell
python -m alter model=mwgbgt dataset=ABIDE dataset.path=data/mwgbgt/abide.npy preprocess.continus=false
```

ADHD/ADNI 分别使用 `dataset=ADHD`、`dataset=ADNI`。保持原 loader 的 NPY 字典格式：ABIDE 使用 timeseires/corr/label/site，ADHD 使用 timeseires/adj/label，ADNI 使用 timeseires/corr/label（也支持 adj）。标签从 0 连续编号。原入口依赖已有的 Hydra、wandb；本地验证可设置 `$env:WANDB_MODE='disabled'`。

默认 3 个窗口、长度为整段序列的 50%。消融参数：`model.fusion=mean`、`model.fusion=attention`、`model.fixed_granules=true`、`model.full_series=true`。建议先关闭 mixup 验证窗口方法；原训练器仍支持开启 mixup。

## 数据要求与兼容修正

### 速度与进度

默认在 CPU 上完成不可学习的窗口构图与谱划分（`preparation_device=cpu`、`cpu_threads=4`），把结果保存在最多 2048 条记录的 CPU 内存缓存中（`cache_records`）。缓存按实际时间序列内容区分，输入变化会重新计算；模型参数、图表征和预测结果从不缓存。开启 mixup 时训练前向不使用缓存。正常的固定窗口实验中，每条记录的划分只需计算一次。ABIDE 全数据的缓存约占 0.6 GB 内存；不占用 GPU 显存，也不写入权重文件。设置 `model.cache_records=0` 可关闭。

相同 ROI 有效性掩码、窗口长度和粒球数量的窗口会分组编码，`encoder_batch_size=16` 控制每次编码的最大窗口数；显存不足时可改为 4 或 8。每个窗口的 DEC 目标与损失仍独立计算，避免不同样本互相影响聚类目标。`preparation_device=model` 可恢复在模型设备上做预处理，主要用于对照检查。

默认 `progress_every=0`，关闭批次及阶段提示；窗口准备进度和样本掩码统计改为 DEBUG 日志。正常 INFO 日志仅保留每轮指标、早停及最终最佳结果。需要批次提示时可设置 `model.progress_every=10`。

默认 `model.early_stopping_patience=15`：验证 AUC 连续 15 轮未超过历史最佳值时停止。每次改善立即保存 `best_model.pt`，结束后恢复最佳权重并保存为 `model.pt`。设置为 0 可关闭早停。训练配置中的 `training.early_stopping_patience`（若显式提供）优先。早停保持原学习率调度总长度，不按提前结束的轮数重算学习率；它不保证训练准确率低于 100%，也不保证提升验证或测试成绩。

### 损失尺度修复

当前推荐基线为 `model=mwgbgt`：DEC 宽度 32、分类器隐藏宽度 256、
分类器 dropout 0、读出 dropout 0.3、注意力 dropout 0.1；
默认 Adam 学习率 1e-4、权重衰减 1e-4、标签平滑 0、200 轮余弦周期。
保留数值/损失修复、静默批次进度、验证集早停和最佳权重保存。
这恢复原始超参数，不回退代码，不能声称精确复现历史验证 AUC 0.7630。

```bash
WANDB_MODE=disabled python -m alter model=mwgbgt dataset=ABIDE dataset.path=alter/abide.npy seed=0 preprocess.continus=false dataset.drop_last=false
```

MWGBGT 使用固定 `loss_reference_batch_size=16`，不随实际批大小改变。
日志中的训练损失为 `CE_mean + dec_loss_weight / 16 * DEC_mean`；
反向传播使用上述损失乘以 16。这样默认权重下，16 样本批次与原公式
`CE_sum + DEC_mean` 数学等价，保留原梯度尺度及权重衰减的相对尺度；
不足 16 样本的末批也使用相同的 CE/DEC 比例。不要随 batch_size 修改该参考值。
验证和测试仍报告每样本平均交叉熵。其他模型原有的损失接口保持不变。
此修复保证目标权重一致，不代表不同批大小的优化轨迹相同，也不保证提高 AUC。

### 学习率周期设置

为避免漏加学习率参数，提供独立配置 `model=mwgbgt_decay30`。它继承
`mwgbgt` 的全部模型参数，仅设置 `lr_decay_epochs=30`。优化器中显式的
非空 `decay_epochs` 优先于该预设；原 `model=mwgbgt` 默认保持原周期。

```bash
WANDB_MODE=disabled python -m alter model=mwgbgt_decay30 dataset=ABIDE dataset.path=alter/abide.npy seed=0 preprocess.continus=false dataset.drop_last=false
```

默认参数下，第 0 轮结束 LR 约 `9.975e-05`，第 9 轮约 `7.750e-05`，
第 29 轮达到 `1e-05`。以相同 seed、数据划分和 drop_last 设置的 `mwgbgt`
为对照，根据验证集结果评估；未完成真实多种子实验前不声称改善泛化。

`optimizer.0.lr_scheduler.decay_epochs=null` 保留原衰减周期；设为 `30` 时，余弦学习率在第 30 轮结束达到目标值，随后保持目标值，不会重新上升。最大训练轮数和早停独立控制。此项是待验证的实验选项，不是已证实能提高 AUC 的修复。

```bash
WANDB_MODE=disabled python -m alter model=mwgbgt dataset=ABIDE dataset.path=alter/abide.npy seed=0 preprocess.continus=false dataset.drop_last=false optimizer.0.lr_scheduler.decay_epochs=30
```

对照实验保持其余参数相同，只把 `decay_epochs` 改为 `null`。两组都使用 `dataset.drop_last=false`，确保每轮使用全部训练记录。调度步数现按实际 DataLoader 批次数计算；此前 `drop_last=true` 时仍向上取整，导致计划步数偏大。日志新增 Val Loss 供诊断，检查点和早停仍仅依据 Val AUC。不要根据测试集逐轮最高值选择配置。

速度检查：`python -m tools.benchmark_mwgbgt`。该脚本只测 CPU 上缓存预热后的推理时间，不代表 GPU 训练时间或模型分类性能。

原始数据存在重复记录、标签冲突、恒定 ROI。当前按保留原样本数量的方案处理恒定 ROI；所有对照应使用同一队列、同一划分和一致的无效 ROI 处理规则。原 loader 按记录划分；缺少真实受试者身份时，无法保证同一受试者不同扫描不会跨集合。掩码不会解决重复记录或标签冲突。

此次修正原分层划分的验证/测试大小颠倒、非分层入口参数不匹配，以及验证 AUC 为 0 时无法保存最佳权重的问题。原训练器增加训练集统计量初始化，并支持跟随模型的 CPU/CUDA 设备。所有模型共享修正后的划分，历史结果需在同一划分下重跑比较。

历史独立训练权重及其验证记录属于旧核心接口；本目录模型请通过本配置及原项目入口使用。
