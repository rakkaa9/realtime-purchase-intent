# 模块 9：时间外概率校准选择

## 1. 模块目标

模块8选出的31叶LightGBM已经具有良好的排序能力和原始概率质量。模块9检验额外校准能否形成稳定改善，并在以下三种方案中选择最终方法：

- `identity`：直接保留LightGBM原始概率；
- `platt`：使用逻辑函数调整原始概率的整体斜率和截距；
- `isotonic`：使用单调分段函数修正局部概率偏差。

概率校准只改变“分数对应多少购买概率”，不重新训练LightGBM，也不增加用户、商品或行为特征。

## 2. 为什么保留Identity

模块8校准段原始结果已经达到：

- 实际购买率约1.4070%；
- 平均预测概率约1.3474%；
- ECE约0.000810；
- Log Loss约0.04614。

这些结果已经较好。若Platt或Isotonic没有形成明确改善，增加校准器只会提高流程复杂度和时间漂移风险，因此原始概率是正式候选，不是无条件采用校准。

## 3. 校准数据的时间切分

模块8生成204,411条校准段原始概率。模块9再次按预测时间划分：

```text
校准拟合段 → 15分钟边界清除 → 方法选择段 → 测试集
```

- 前50%时间范围用于拟合Platt和Isotonic；
- 后50%时间范围用于评价Identity、Platt和Isotonic；
- 方法选择边界前15分钟的预测被排除，确保拟合样本的标签窗口不进入选择段；
- 测试集不读取、不预测、不参与方法选择。

方法确定后，使用完整204,411条校准数据重新拟合最终校准器。完整校准数据上的同样本指标不作为结果汇报，最终可信评价保留到测试集。

## 4. 三种方法

### 4.1 Identity

直接输出LightGBM原始概率。它没有参数，完整保留排序，是所有校准方法必须超过的基准。

### 4.2 Platt

先将LightGBM概率转换为Log Odds：

```text
logit(p) = log(p) - log(1-p)
```

再拟合一个只有斜率和截距的一维逻辑回归。输入概率在转换前裁剪到 `[1e-12, 1-1e-12]`，避免对0或1取对数。

若拟合斜率为正，Platt是严格单调变换，因此不会改变事件排序。

### 4.3 Isotonic

Isotonic学习单调不下降的分段概率映射，可以修正更复杂的局部偏差。它可能让多个原始概率映射到同一个结果，因此可能轻微降低ROC-AUC、AP或Top-K排序精度。

超出校准拟合段概率范围的输入使用边界值截断，避免最终测试预测无法映射。

## 5. 评价指标

概率质量：

- Log Loss；
- Brier Score；
- 10个等频概率箱的ECE；
- 平均预测概率与真实购买率的绝对偏差；
- 各概率箱的预测均值与观察购买率。

排序保护：

- ROC-AUC；
- Average Precision；
- Top 1%、5%、10%的Precision、Recall和Lift。

## 6. 校准器门槛和选择规则

Platt或Isotonic必须同时满足：

- 相比Identity，Log Loss至少降低0.0001；
- Brier Score降低；
- ECE降低；
- 平均预测概率偏差缩小；
- ROC-AUC下降不超过0.002；
- Average Precision下降不超过0.005；
- 输出映射保持单调。

通过全部门槛的方法中选择方法选择段Log Loss最低者；若都没有通过，最终选择Identity。

选择规则在运行结果出现前固定，避免看完指标后临时改变标准。

## 7. 基础模型绑定

最终校准器文件记录：

- 模块8选中的候选名称和最佳轮数；
- `models/lightgbm_raw.txt` 的SHA-256；
- 校准方法及其参数；
- 完整校准数据的时间范围、行数和正例数；
- scikit-learn版本和概率裁剪规则。

这可以防止校准器错误应用到另一个LightGBM模型的概率上。

## 8. 输入与输出

输入：

- `data/processed/calibration_raw_predictions.parquet`
- `models/lightgbm_raw.txt`
- `outputs/module8_tree_report.json`

输出：

- `models/probability_calibrator.joblib`
- `data/processed/calibration_method_predictions.parquet`
- `outputs/module9_calibration_report.json`
- `outputs/module9_calibration_report.md`

方法预测表只保存后半段的公平选择结果，包括三种方法的概率及最终选中的方法，不包含测试集。

## 9. 运行方法

在项目根目录执行：

```powershell
cd E:\realtime-purchase-intent
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe src\calibrate_probabilities.py
```

若模块9输出已存在并确认需要重新生成：

```powershell
.\.venv\Scripts\python.exe src\calibrate_probabilities.py --overwrite
```

模块9只处理约20万条概率记录，不重新训练LightGBM，运行时间和内存占用应明显低于模块8。

方法选择预测先分批写入临时CSV，再由DuckDB批量读取、排序并压缩为Parquet；不再通过
`executemany`逐行插入DuckDB。这个改动只优化输出性能，不改变任何预测概率、评价指标或
校准选择规则。临时CSV和未完成的Parquet在成功或失败后都会清理。

## 10. 工程验收

- 模块8报告状态、候选质量和测试集封存状态通过；
- 校准原始概率数量与模块8报告一致；
- 校准拟合段和方法选择段均包含正负样本；
- 拟合样本的15分钟标签窗口不进入选择段；
- 三种方法在同一选择样本上评价；
- 最终校准器只使用校准数据重拟合；
- 输出概率有限且位于0到1；
- 最终校准器与LightGBM模型哈希绑定；
- 测试集未生成预测；
- 报告工程状态为 `PASS`。
