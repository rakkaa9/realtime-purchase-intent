# 模块 10：最终测试集评价报告

工程状态：**PASS**  
质量观察：**STABLE**  
最终校准方法：**identity**

## 1. 最终整体结果

| 指标 | 最终模型 | 测试购买率常数基线 |
| --- | ---: | ---: |
| 测试样本 | 409,145 | 409,145 |
| 正例 | 5,265 | 5,265 |
| 购买率 | 1.2868% | 1.2868% |
| 平均预测概率 | 1.3006% | 1.2868% |
| ROC-AUC | 0.924647 | 0.500000 |
| Average Precision | 0.317392 | 0.012868 |
| Log Loss | 0.043848 | 0.068801 |
| Brier Score | 0.010253 | 0.012703 |
| ECE | 0.000291 | 0.000000 |

## 2. 预先固定的质量提示

| 提示 | 结果 |
| --- | --- |
| `roc_auc_drop_exceeds_0_03` | 未触发 |
| `average_precision_relative_drop_exceeds_20pct` | 未触发 |
| `log_loss_worse_than_test_prevalence_constant` | 未触发 |
| `ece_exceeds_0_005` | 未触发 |

提示用于解释时间外表现，不允许据此重新选择模型或校准器。

## 3. 场景分组

| 分组 | 场景 | 样本 | 购买率 | ROC-AUC | AP | Log Loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| current_event | view | 398,537 | 0.7292% | 0.884861 | 0.126121 | 0.032965 |
| current_event | addtocart | 10,608 | 22.2379% | 0.757867 | 0.512378 | 0.452734 |
| same_item_history | first_trigger_for_user_item | 324,757 | 0.5644% | 0.886858 | 0.123368 | 0.026398 |
| same_item_history | repeated_trigger_for_user_item | 84,388 | 4.0669% | 0.906975 | 0.410638 | 0.111002 |
| user_history | first_eligible_user_trigger | 212,898 | 0.3344% | 0.849100 | 0.035663 | 0.019018 |
| user_history | user_has_prior_eligible_trigger | 196,247 | 2.3200% | 0.919725 | 0.357157 | 0.070785 |
| item_history | item_has_no_prior_event | 16,477 | 0.1153% | 样本不足 | 样本不足 | 样本不足 |
| item_history | item_has_prior_event | 392,668 | 1.3360% | 0.922753 | 0.318327 | 0.045399 |
| category_metadata | category_known | 362,814 | 1.4010% | 0.920675 | 0.322047 | 0.047338 |
| category_metadata | category_missing | 46,331 | 0.3928% | 0.940497 | 0.214231 | 0.016520 |
| availability_metadata | availability_known | 363,446 | 1.3988% | 0.920717 | 0.320577 | 0.047302 |
| availability_metadata | availability_missing | 45,699 | 0.3961% | 0.930223 | 0.232468 | 0.016381 |

分组正例或负例少于预先规定的数量时，只报告规模和购买率。

## 4. 时间稳定性

| 时间片 | 样本 | 购买率 | ROC-AUC | AP | Log Loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| time_slice_1 | 81,829 | 1.3638% | 0.926268 | 0.348118 | 0.044975 |
| time_slice_2 | 81,829 | 1.3907% | 0.915638 | 0.330519 | 0.047517 |
| time_slice_3 | 81,829 | 1.1463% | 0.923847 | 0.252198 | 0.041655 |
| time_slice_4 | 81,829 | 1.3259% | 0.923790 | 0.318416 | 0.044967 |
| time_slice_5 | 81,829 | 1.2074% | 0.934753 | 0.338615 | 0.040127 |

## 5. 测试集纪律

测试集已经完成第一次正式开启。此后可复现同一评价，但不得使用测试结果继续调参、换模型或重新选择校准方法。
