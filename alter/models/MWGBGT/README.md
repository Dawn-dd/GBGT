# MWGBGT 模型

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

若训练报 `Constant ROI inside a window`，表示原始记录在某些窗口中包含恒定 ROI。仅处理一个数据集即可，不需要同时准备三个数据集。例如在 Linux 项目根目录执行：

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

原始数据存在重复记录、标签冲突、恒定 ROI。正式实验仍需质量检查和去重，并在同一划分下比较。模型对恒定 ROI 和非有限值明确报错，不伪造相关系数。原 loader 按记录划分；缺少真实受试者身份时，无法保证同一受试者不同扫描不会跨集合。

此次修正原分层划分的验证/测试大小颠倒、非分层入口参数不匹配，以及验证 AUC 为 0 时无法保存最佳权重的问题。原训练器增加训练集统计量初始化，并支持跟随模型的 CPU/CUDA 设备。所有模型共享修正后的划分，历史结果需在同一划分下重跑比较。

历史独立训练权重及其验证记录属于旧核心接口；本目录模型请通过本配置及原项目入口使用。
