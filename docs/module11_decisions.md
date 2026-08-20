# 模块 11：冻结模型推理封装

## 1. 模块目标

模块11将模块8选出的LightGBM和模块9确定的概率方案封装成独立推理接口，使模型能够脱离训练、标签和测试评价脚本，对新的时点特征快照输出未来15分钟购买当前商品的概率。

本模块不改变：

- 56个模型特征及其顺序；
- 31叶LightGBM结构；
- 143轮迭代；
- Identity概率方案；
- 模块10最终测试结论。

## 2. 封装边界

输入是已经由模块4和模块5规则构造完成的特征快照，不是单条原始浏览事件。

```text
原始事件流
  → 会话与历史状态
  → 56个时点特征
  → 模块11推理接口
  → 15分钟购买概率
```

模块11负责最后两步。在线维护用户历史、商品历史和会话状态需要额外的流式特征服务，当前项目没有声称已经完成该生产系统。

## 3. `PurchaseIntentModel`

文件：`src/inference.py`

加载方式：

```python
from pathlib import Path
from src.inference import PurchaseIntentModel

model = PurchaseIntentModel.load(
    Path("models/lightgbm_raw.txt"),
    Path("models/probability_calibrator.joblib"),
    Path("outputs/module8_tree_report.json"),
)
```

矩阵预测：

```python
probability = model.predict_matrix(feature_matrix, feature_names)
```

字典记录预测：

```python
probability = model.predict_records([feature_record])
```

`load()`依次检查：

1. 模块8报告状态和最终候选是否通过；
2. 报告中的特征顺序是否与代码白名单一致；
3. LightGBM文件SHA-256是否与校准器绑定值一致；
4. 候选名称和最佳轮数是否一致；
5. LightGBM内部保存的特征顺序是否一致。

`predict_matrix()`只调用：

```text
LightGBM Booster.predict(num_iteration=143)
→ apply_calibrator(identity)
→ 有限且位于[0,1]的概率
```

它不包含`fit()`、`train()`、标签或评价指标。

## 4. 批量推理入口

文件：`src/score_snapshots.py`

输入Parquet必须严格包含模块5输出的8个标识字段和56个特征字段，字段名称及顺序完全一致。输出字段为：

```text
snapshot_id
timestamp_ms
visitorid
itemid
purchase_probability_15m
calibration_method
```

脚本分批读取和预测，不要求把全部特征一次性载入内存。输出先写入临时文件，全部检查通过后再原子替换正式Parquet，避免中断时留下半成品。

## 5. 运行方法

先运行全部测试：

```powershell
cd E:\realtime-purchase-intent
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

使用现有特征表进行1000行无标签推理冒烟测试：

```powershell
.\.venv\Scripts\python.exe src\score_snapshots.py `
  --input data\processed\snapshot_features.parquet `
  --output outputs\module11_smoke_probabilities.parquet `
  --limit 1000
```

完整批量推理时去掉`--limit`并指定新的输出路径。

## 6. 输出与验收

运行后生成：

- 指定的概率Parquet；
- `outputs/module11_inference_report.json`；
- `outputs/module11_inference_report.md`。

验收条件：

- 模型、校准器和模块8报告绑定一致；
- 输入特征契约严格一致；
- 每个快照恰好一个概率；
- 所有概率有限且位于0到1；
- 输出不包含标签；
- 推理过程中没有训练和指标选择；
- 模块状态为`PASS`。
