# 模块 7：基线模型报告

状态：**PASS**  
生成时间（UTC）：2026-08-17T08:04:16.510795+00:00  
运行时间：108.384000 秒

## 1. 验证集结果

| 模型 | ROC-AUC | Average Precision | Log Loss | Brier Score | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 训练集购买率常数 | 0.500000 | 0.013439 | 0.071267 | 0.013258 | 0.000302 |
| 增量逻辑回归 | 0.760912 | 0.219388 | 0.174206 | 0.012842 | 0.012679 |

- AP相对常数基线倍数：16.325
- Log Loss降低：-0.102939
- Brier Score降低：0.000417
- 选中轮次：3

## 2. 训练轮次

| 轮次 | 验证Log Loss | AP | ROC-AUC | Brier |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.351619 | 0.191298 | 0.729409 | 0.013216 |
| 2 | 0.234376 | 0.205541 | 0.744035 | 0.013043 |
| 3 | 0.174206 | 0.219388 | 0.760912 | 0.012842 |

## 3. 标准化系数

### 正向系数

| 特征 | 系数 |
| --- | ---: |
| `log1p__session_item_prior_view_count` | 3.409178 |
| `log1p__user_prior_transaction_count` | 3.388517 |
| `log1p__user_prior_view_count` | 2.427960 |
| `item_available` | 1.915117 |
| `log1p__user_item_prior_view_count` | 1.850873 |
| `log1p__session_prior_view_count` | 1.811169 |
| `current_event_is_addtocart` | 1.519710 |
| `log1p__user_item_prior_event_count` | 1.326418 |
| `log1p__user_item_prior_trigger_count` | 1.185073 |
| `session_item_has_prior_addtocart` | 1.119714 |

### 负向系数

| 特征 | 系数 |
| --- | ---: |
| `log1p__user_item_trigger_index` | -5.199622 |
| `log1p__user_trigger_index` | -3.686958 |
| `log1p__user_prior_addtocart_count` | -2.365989 |
| `log1p__session_trigger_index` | -1.956532 |
| `log1p__session_item_prior_addtocart_count` | -1.633090 |
| `user_item_was_purchased_before` | -1.507269 |
| `log1p__session_prior_event_count` | -1.458635 |
| `is_user_item_first_seen` | -1.378230 |
| `user_item_prior_purchase_rate` | -1.376956 |
| `log1p__item_prior_view_count` | -1.364471 |

系数反映线性相关关系，不直接代表因果影响。类别编号未作为连续数值进入逻辑回归。

## 4. 不变量

| 检查 | 结果 |
| --- | --- |
| `scaler_fitted_on_all_training_rows` | 通过 |
| `validation_predictions_cover_validation_split` | 通过 |
| `test_predictions_not_generated` | 通过 |
| `probabilities_are_finite_and_bounded` | 通过 |
| `saved_model_exists` | 通过 |

本模块只评价验证集。测试集保留到模型、校准和业务决策方案全部确定后再使用。
