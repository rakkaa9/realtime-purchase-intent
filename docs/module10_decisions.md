# 模块 10：最终测试集评价

## 1. 目的

模块10在所有模型选择和概率校准决定完成后，第一次正式打开封存测试集，评价最终系统在更晚时间段上的真实泛化表现。

固定方案为：

- 模块8选出的31叶LightGBM；
- 模块8确定的最佳迭代轮数143；
- 模块9选择的Identity，即最终概率等于LightGBM原始概率；
- 不重新训练，不重新选择特征、模型、轮数或校准方法。

实际运行时仍从模块8报告读取候选名称和最佳轮数，并校验模型文件SHA-256与模块9校准器记录完全一致，防止人工传错文件。

## 2. 测试集纪律

测试集此前没有参与：

- 特征选择；
- LightGBM结构和轮数选择；
- 概率校准方法选择；
- 评价门槛制定。

模块10运行后，允许为了排查代码故障或复现报告再次执行同一套评价，但不得根据测试结果调参、换模型或改变校准方法。若发现性能下降，应如实记录为时间外风险。

## 3. 整体评价

最终报告包含：

- ROC-AUC和Average Precision，衡量排序能力；
- Log Loss、Brier Score和10等频箱ECE，衡量概率质量；
- 实际购买率、平均预测概率和校准箱；
- Top 1%、5%、10%的Precision、Recall和Lift；
- 测试集实际购买率常数预测作为概率基线；
- LightGBM原始概率和最终校准概率，方便确认Identity是否保持完全一致。

## 4. 预先固定的质量提示

以下条件只触发风险提示，不改变工程验收状态，也不允许据此继续调参：

- 测试ROC-AUC相比模块8校准段下降超过0.03；
- 测试AP相比模块8校准段相对下降超过20%；
- 最终模型测试Log Loss不优于测试购买率常数基线；
- 测试ECE超过0.005。

`quality_status=STABLE`表示均未触发，`quality_status=ALERT`表示至少触发一项。`status=PASS`只表示数据、模型绑定、预测覆盖和评价流程等工程不变量成立。

## 5. 场景分组

在不改变样本和概率的前提下，分别查看：

- 当前触发事件：view / addtocart；
- 同一用户—商品：首次触发 / 重复触发；
- 用户历史：首次合格触发 / 已有历史触发；
- 商品历史：无历史事件 / 已有历史事件；
- 类别属性：已知 / 缺失；
- 库存属性：已知 / 缺失。

每个分组至少包含50个正例和50个负例才报告完整指标；否则只报告样本数、正例数和购买率，避免把小样本波动当作模型规律。

## 6. 时间稳定性

测试样本按时间排序并等量切成5段，逐段报告购买率、ROC-AUC、AP、Log Loss、Brier和ECE。这样可以观察模型在测试期内部是否持续衰减。它是诊断结果，不作为新一轮模型选择依据。

## 7. 输入与输出

输入：

- `data/processed/snapshot_features.parquet`
- `data/processed/snapshot_model_stage_assignments.parquet`
- `models/lightgbm_raw.txt`
- `models/probability_calibrator.joblib`
- `outputs/module8_tree_report.json`
- `outputs/module9_calibration_report.json`

输出：

- `data/processed/test_final_predictions.parquet`
- `outputs/module10_final_test_report.json`
- `outputs/module10_final_test_report.md`

测试预测表只保留快照ID、预测时间、真实标签、原始概率、最终概率和校准方法。大体积特征不重复写入。

## 8. 运行方法

在项目根目录执行：

```powershell
cd E:\realtime-purchase-intent
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe src\evaluate_final_test.py
```

输出已经存在时程序默认拒绝覆盖。只有确认是在复现完全相同的冻结方案时，才使用：

```powershell
.\.venv\Scripts\python.exe src\evaluate_final_test.py --overwrite
```

## 9. 工程验收

- 模块8、模块9状态和不变量均为PASS；
- 两个上游报告都证明此前未生成测试预测；
- LightGBM文件哈希与校准器绑定信息一致；
- 模型候选名称、最佳轮数与校准器记录一致；
- 测试样本数与模块8封存数量一致；
- 特征顺序与LightGBM保存的顺序一致；
- 每个测试快照恰好生成一个有限且位于0到1的概率；
- 全流程没有训练和模型选择；
- 报告工程状态为PASS。
