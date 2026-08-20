# 模块 8：LightGBM非线性模型报告

状态：**PASS**  
生成时间（UTC）：2026-08-18T02:57:36.123125+00:00  
运行时间：1,555.288000 秒

## 1. 验证阶段时间切分

| 阶段 | 快照数 | 正例数 | 正例率 |
| --- | ---: | ---: | ---: |
| train | 1,909,113 | 26,233 | 1.3741% |
| tuning | 204,214 | 2,618 | 1.2820% |
| calibration | 204,411 | 2,876 | 1.4070% |
| test | 409,145 | 5,265 | 1.2868% |

- 调参—校准边界：2015-08-14T01:50:04.589000+00:00
- 边界清除：195 条
- 测试集仍保留：409,145 条

## 2. 调参段公平基线

| 模型 | ROC-AUC | Average Precision | Log Loss | Brier Score |
| --- | ---: | ---: | ---: | ---: |
| 训练集购买率常数 | 0.500000 | 0.012820 | 0.068623 | 0.012656 |
| 模块7逻辑回归 | 0.766041 | 0.217611 | 0.163416 | 0.012247 |

## 3. LightGBM候选模型

| 候选 | 最佳轮数 | Log Loss | AP | ROC-AUC | 质量门槛 |
| --- | ---: | ---: | ---: | ---: | --- |
| conservative_31_leaves | 143 | 0.042431 | 0.345016 | 0.930721 | 通过 |
| balanced_63_leaves | 78 | 0.042653 | 0.345460 | 0.929408 | 通过 |
| flexible_127_leaves | 88 | 0.042654 | 0.344031 | 0.929080 | 通过 |

选中：`conservative_31_leaves`，最佳轮数为 143。  
全部质量门槛：**通过**。

选中模型在调参段：AP=0.345016，Log Loss=0.042431。  
重训模型在校准段的原始概率：AP=0.350532，Log Loss=0.046137，ECE=0.000810。

校准段指标只用于描述固定模型的原始概率，不参与模块8的候选选择。模块9将在该段拟合概率校准器。

## 4. 特征重要性（Gain）

| 特征 | Gain占比 | 分裂次数 |
| --- | ---: | ---: |
| `current_event_is_addtocart` | 34.28% | 105 |
| `user_prior_addtocart_count` | 16.61% | 74 |
| `item_category_id` | 11.25% | 1,921 |
| `user_prior_purchase_rate` | 9.34% | 85 |
| `seconds_since_previous_user_item_event` | 4.63% | 80 |
| `session_prior_addtocart_count` | 4.45% | 53 |
| `item_available` | 2.96% | 99 |
| `item_parent_category_id` | 2.24% | 489 |
| `seconds_since_previous_user_event` | 1.93% | 76 |
| `user_prior_transaction_count` | 1.51% | 79 |
| `user_item_prior_view_count` | 1.49% | 55 |
| `item_prior_addtocart_count` | 1.45% | 122 |
| `item_prior_purchase_rate` | 1.09% | 105 |
| `availability_age_days` | 1.00% | 150 |
| `event_hour_utc` | 0.90% | 268 |

特征重要性表示模型使用程度，不代表因果影响。

## 5. 工程不变量

| 检查 | 结果 |
| --- | --- |
| `source_and_stage_invariants_passed` | 通过 |
| `stage_assignment_output_matches_retained_rows` | 通过 |
| `selected_model_was_chosen_without_calibration_labels` | 通过 |
| `final_refit_uses_train_and_tuning_only` | 通过 |
| `calibration_predictions_cover_calibration_rows` | 通过 |
| `calibration_probabilities_are_finite_and_bounded` | 通过 |
| `test_predictions_not_generated` | 通过 |
| `saved_model_exists` | 通过 |

本模块没有生成任何测试集预测。
