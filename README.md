# Real-time Purchase Intent Prediction

基于RetailRocket电商行为日志，在用户每次浏览或加购后，预测其未来15分钟内购买当前商品的概率。项目覆盖需求定义、时点标签、无泄漏特征、时间切分、基线模型、LightGBM、概率校准、封存测试和可复用批量推理。

> 当前完成离线历史回放和无标签批量推理。项目按实时场景设计，但未声称已经实现生产级事件流、在线特征存储或单请求服务。

数据来源：[RetailRocket recommender system dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset)

## 最终结果

最终模型为31叶、143轮LightGBM，概率方案为Identity。所有选择均在打开测试集前完成。

| 封存测试集指标 | 结果 |
| --- | ---: |
| 测试快照 | 409,145 |
| 正例 / 购买率 | 5,265 / 1.2868% |
| ROC-AUC | **0.9246** |
| Average Precision | **0.3174** |
| Log Loss | **0.04385** |
| Brier Score | **0.01025** |
| 10-bin ECE | **0.000291** |

概率排序能够把有限业务资源集中到高意向事件：

| 处理范围 | Precision | 覆盖全部购买 | Lift |
| --- | ---: | ---: | ---: |
| Top 1% | 40.98% | 31.85% | 31.85倍 |
| Top 5% | 17.05% | 66.27% | 13.25倍 |
| Top 10% | 9.95% | 77.30% | 7.73倍 |

![Top-K business value](reports/figures/top_k_business_value.png)

## 预测问题

每个符合条件的view或addtocart事件产生一条预测快照。对发生在时间`t`的用户—商品事件：

```text
X：t时刻及以前可获得的用户、会话、用户—商品、商品和类别信息
Y：同一用户是否在(t, t+15分钟]购买当前商品
输出：P(Y=1 | X)
```

同一用户可以产生多条快照，模型会随着新行为到达更新购买概率。15分钟会话用于构造上下文特征，不限制预测触发。

## 方法主线

```mermaid
flowchart LR
    A[RetailRocket CSV] --> B[事件清洗与15分钟会话]
    B --> C[预测快照与15分钟标签]
    C --> D[严格时点行为特征]
    D --> E[ASOF商品与类别属性]
    E --> F[时间切分与15分钟边界清除]
    F --> G[常数与逻辑回归基线]
    G --> H[LightGBM模型选择]
    H --> I[Identity / Platt / Isotonic校准选择]
    I --> J[一次性封存测试]
    J --> K[冻结模型批量推理]
```

关键设计：

- 46个行为特征和10个商品属性特征全部服从预测时点边界；
- 使用`LAG`及窗口累计构造历史行为，不把当前和未来事件计入历史；
- 使用`ASOF LEFT JOIN`匹配预测时点已经存在的最近商品属性；
- 按时间划分训练、调参、校准和测试阶段；
- 每个阶段边界前清除15分钟，避免前段标签窗口进入后段；
- 比较常数基线、增量逻辑回归以及31/63/127叶LightGBM；
- 在独立时间段比较Identity、Platt和Isotonic，最终保留原始LightGBM概率；
- 测试集直到模型、143轮和校准方法全部冻结后才首次打开。

## 概率质量与时间稳定性

整体平均预测概率为1.3006%，实际购买率为1.2868%，测试ECE为0.000291。

![Probability calibration](reports/figures/probability_calibration.png)

五个连续测试时间片的ROC-AUC为0.926、0.916、0.924、0.924和0.935，没有持续衰退趋势。

![Chronological stability](reports/figures/time_stability.png)

## 模型与函数

| 阶段 | 具体实现 |
| --- | --- |
| 逻辑回归基线 | `StandardScaler` + `SGDClassifier(loss="log_loss", average=True)` |
| 树模型 | `lightgbm.Dataset` + `lightgbm.train` |
| 概率校准候选 | Identity、`LogisticRegression`、`IsotonicRegression` |
| 最终推理 | `PurchaseIntentModel` + `Booster.predict(num_iteration=143)` |
| 评价 | ROC-AUC、AP、Log Loss、Brier、ECE和Top-K Lift |

完整模块输入、处理、关键函数和输出见[项目实现主线](docs/project_walkthrough.md)。

## 项目结构

```text
realtime-purchase-intent/
├── configs/                 # LightGBM候选配置
├── data/                    # 本地原始和派生数据，Git中只保留目录
├── docs/                    # 需求、各模块决策、模型卡与发布说明
├── models/                  # 冻结模型；公开前检查体积
├── outputs/                 # 小型报告可公开，Parquet不公开
├── reports/figures/         # 根据最终报告生成的展示图
├── scripts/                 # GitHub公开仓库检查
├── src/                     # 数据、训练、评价、推理和绘图代码
├── tests/                   # 合成数据单元测试
├── requirements.txt
└── requirements-dev.txt
```

## 环境与数据

- Python 3.14；
- Windows PowerShell；
- DuckDB 1.5.4；
- scikit-learn 1.9.0；
- LightGBM 4.7.0。

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

从Kaggle下载并将以下文件放入`data/raw/`：

```text
events.csv
item_properties_part1.csv
item_properties_part2.csv
category_tree.csv
```

原始数据及任何Parquet不会提交到GitHub。

## 完整复现

在项目根目录依次执行：

```powershell
.\.venv\Scripts\python.exe src\inspect_data.py
.\.venv\Scripts\python.exe src\build_sessions.py
.\.venv\Scripts\python.exe src\build_labels.py
.\.venv\Scripts\python.exe src\build_behavior_features.py
.\.venv\Scripts\python.exe src\build_item_features.py
.\.venv\Scripts\python.exe src\build_time_splits.py
.\.venv\Scripts\python.exe src\train_baseline.py
.\.venv\Scripts\python.exe src\train_tree_model.py
.\.venv\Scripts\python.exe src\calibrate_probabilities.py
.\.venv\Scripts\python.exe src\evaluate_final_test.py
```

测试集只能在所有模型选择完成后用于最终评价。复现同一流程不代表可以依据测试结果重新调参。

## 冻结模型推理

模块11接收已经构造完成的64列快照表，其中包含8个标识字段和56个模型特征：

```powershell
.\.venv\Scripts\python.exe src\score_snapshots.py `
  --input data\processed\snapshot_features.parquet `
  --output outputs\inference_probabilities.parquet `
  --limit 1000
```

输出包含`snapshot_id`、`timestamp_ms`、`visitorid`、`itemid`、`purchase_probability_15m`和`calibration_method`。

推理类会检查LightGBM文件SHA-256、候选名称、143轮、校准器绑定和特征顺序。详细接口见[模块11说明](docs/module11_decisions.md)。

## 测试与公开检查

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

初始化Git并暂存文件后：

```powershell
.\.venv\Scripts\python.exe scripts\check_public_repo.py
```

完整发布步骤见[GitHub公开发布说明](docs/github_publish_guide.md)。

图表需要重新生成时安装开发依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe src\generate_figures.py
```

## 适用范围与限制

- 适合推荐排序、运营优先级和有限资源分配；
- 购买概率不能证明优惠券或提醒会带来增量购买，干预策略仍需A/B测试或增益模型；
- 加购场景的购买概率存在约1.57个百分点低估；
- 新商品测试正例只有19个，冷启动表现无法稳定评价；
- 当前没有生产级在线特征服务，离线吞吐量不能解释为线上单请求延迟；
- 迁移到其他平台需要重新训练、校准和独立验证。

更多信息见[模型卡](docs/model_card.md)、[模块10最终测试定义](docs/module10_decisions.md)和[模块12公开整理说明](docs/module12_decisions.md)。
