# 模块 9：概率校准报告

状态：**PASS**  
生成时间（UTC）：2026-08-18T04:19:59.688657+00:00  
运行时间：1,176.442000 秒

## 1. 校准数据的时间外选择

| 阶段 | 快照数 | 正例数 | 正例率 |
| --- | ---: | ---: | ---: |
| fit | 101,938 | 1,494 | 1.4656% |
| purged | 267 | 6 | 2.2472% |
| selection | 102,206 | 1,376 | 1.3463% |

- 方法选择段开始：2015-08-19T22:29:51.794000+00:00
- 边界清除窗口：15分钟
- 测试集：未访问

## 2. 方法比较

| 方法 | Log Loss | Brier | ECE | AP | ROC-AUC | 门槛 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| identity | 0.044851 | 0.010567 | 0.000627 | 0.338501 | 0.924875 | 基准 |
| platt | 0.044846 | 0.010573 | 0.000476 | 0.338501 | 0.924875 | 未通过 |
| isotonic | 0.046874 | 0.010594 | 0.000541 | 0.325409 | 0.924161 | 未通过 |

最终选择：**identity**  
理由：no calibrator produced material probability improvement without violating a gate; retain raw LightGBM probability

## 3. 选中方法门槛

| 检查 | 结果 |
| --- | --- |
| `reference_method` | 通过 |
| `probabilities_are_monotonic` | 通过 |

最终校准器使用全部 204,411 条校准数据重新拟合。由于这些数据参与了拟合，本报告不展示重拟合后的同样本指标；最终可信指标将在测试集上一次性评价。

## 4. 工程不变量

| 检查 | 结果 |
| --- | --- |
| `module8_inputs_passed` | 通过 |
| `calibration_time_split_passed` | 通过 |
| `methods_fit_without_test_data` | 通过 |
| `selection_predictions_cover_selection_period` | 通过 |
| `selected_probabilities_are_finite_and_bounded` | 通过 |
| `final_calibrator_refit_on_full_calibration_only` | 通过 |
| `saved_calibrator_exists` | 通过 |
| `test_predictions_not_generated` | 通过 |

模块9没有生成任何测试集预测。
