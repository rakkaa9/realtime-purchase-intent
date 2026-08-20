# 模块 8：验证子切分与LightGBM非线性模型

## 1. 模块目标

模块7已经证明56个候选特征能够有效排序购买意向，但逻辑回归只能表达线性加和关系，且完整验证集上的原始概率明显低估真实购买率。

模块8回答三个问题：

1. 行为次数、行为间隔、当前加购状态和商品状态之间是否存在有价值的非线性交互；
2. 树模型的排序能力能否超过逻辑回归；
3. 未经校准的树模型概率是否至少优于训练集购买率常数基线。

模块8选择LightGBM梯度提升决策树。它适合约190万行表格数据，能够原生处理缺失值和类别变量，并可学习阈值和特征交互。

## 2. 为什么验证集要再切分

模块6建立了训练、验证、测试三个连续时间段。后续既要选择树模型，又要拟合概率校准器，因此模块8将原验证集按时间进一步划分：

```text
训练集 → 调参段 → 15分钟边界清除 → 校准段 → 测试集
```

- 原验证集前50%时间范围用于候选模型比较和早停；
- 后50%时间范围保留给模块9的概率校准；
- 调参—校准边界前15分钟的预测快照被排除，保证调参样本的标签窗口不会进入校准段；
- 测试集不加载成特征矩阵、不生成概率，也不参与任何选择。

边界使用验证快照时间的离散中位数确定，因此各段按真实时间先后排列，不随机打散。

## 3. 公平比较模块7

模块7报告使用整个验证集，不能直接与只在调参段评价的LightGBM比较。模块8读取已经保存的逻辑回归、标准化器和训练集购买率，在完全相同的调参快照上重新计算：

- 训练集购买率常数基线；
- 模块7逻辑回归；
- 三档LightGBM候选模型。

这样模型差异不会与时间区间差异混在一起。

## 4. 特征处理

LightGBM使用模块5的全部56个候选特征。

按类别变量处理：

- UTC小时；
- UTC星期；
- 当前商品类别；
- 父类别；
- 根类别。

类别编号只表达身份，不表达数值大小。缺失值保留为NaN，由LightGBM在训练中学习缺失值的分裂方向。

以下标识列全部排除：

- `snapshot_id`；
- `source_event_id`；
- `timestamp_ms`和`event_time_utc`；
- `visitorid`和`itemid`；
- `session_number`和`session_id`。

它们用于对齐、审计和时间切分，不能成为模型记忆具体用户、商品或时间点的捷径。

## 5. 类别不平衡策略

第一版LightGBM不设置类别权重，也不下采样负例。训练集中已有约2.6万个正例，足够学习主要模式；保留原始样本比例也更有利于输出接近真实发生率的概率。

训练目标为无权重二分类Log Loss。若后续单独实验类别权重，必须重新做概率校准并与本版本比较。

## 6. 三档受控复杂度

公共设置位于 `configs/module8_lightgbm.json`：学习率0.05，最多2000轮，连续100轮调参Log Loss无改善时早停。

只比较三档树复杂度：

| 候选 | 叶子数 | 每个叶子最少样本 |
| --- | ---: | ---: |
| 保守 | 31 | 2,000 |
| 均衡 | 63 | 1,000 |
| 灵活 | 127 | 500 |

这项比较用于判断增加交互复杂度是否带来稳定收益，不进行无边界的大规模参数搜索。固定随机种子、列采样种子和行采样种子，确保结果可复现。

## 7. 选择和质量门槛

每个候选都在调参段检查：

- Average Precision高于逻辑回归；
- ROC-AUC高于逻辑回归；
- Top 1%和Top 5% Lift不低于逻辑回归；
- Log Loss低于训练集购买率常数；
- Brier Score低于训练集购买率常数。

通过全部门槛的候选中选择Log Loss最低者；Log Loss相同时优先Average Precision更高者。

如果没有候选通过全部门槛，仍保存Log Loss最低的诊断模型，但报告会将“候选可接受”记录为失败，不能把它作为最终模型结论。

## 8. 重训与校准段输出

确定模型结构和最佳轮数后，使用训练集与调参段共同重训。最佳轮数固定，不再查看校准标签决定训练过程。

重训模型只对校准段生成原始概率：

- 模块8可以描述这些固定模型概率的指标；
- 校准段结果不反向改变候选选择；
- 模块9使用该段拟合概率校准器；
- 测试集继续封存，直到模型和校准方法全部确定。

## 9. 输入与输出

输入：

- `data/processed/snapshot_features.parquet`
- `data/processed/snapshot_split_assignments.parquet`
- `models/baseline_logistic.joblib`
- `configs/module8_lightgbm.json`

输出：

- `data/processed/snapshot_model_stage_assignments.parquet`
- `data/processed/calibration_raw_predictions.parquet`
- `models/lightgbm_raw.txt`
- `outputs/module8_tree_report.json`
- `outputs/module8_tree_report.md`

## 10. 运行方法

在项目根目录执行：

```powershell
cd E:\realtime-purchase-intent
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe src\train_tree_model.py
```

如果模块8输出已经存在并确认需要重新生成：

```powershell
.\.venv\Scripts\python.exe src\train_tree_model.py --overwrite
```

脚本默认最多使用8个CPU线程。完整数据会在内存中保存约190万行乘56列的单精度训练矩阵；建议运行时关闭占用大量内存的软件。如果4GB DuckDB限制不适合本机，可以使用例如：

```powershell
.\.venv\Scripts\python.exe src\train_tree_model.py --memory-limit 6GB --threads 6
```

## 11. 工程验收

- 模块5特征和模块6分配表逐条对齐；
- 调参、校准和测试按时间排序；
- 调参标签窗口不跨入校准段；
- 模块7基线在同一调参段重新评价；
- 候选选择只使用训练和调参数据；
- 最终重训只使用训练与调参数据；
- 校准概率数量与校准段快照数一致，且全部位于0到1；
- 测试集没有生成预测；
- 模型、分配表、校准原始概率和报告成功生成；
- 报告工程状态为 `PASS`，并单独记录模型质量门槛是否通过。
