# 模块 6：时间切分报告

状态：**PASS**  
生成时间（UTC）：2026-08-17T07:21:22.417183+00:00  
运行时间：0.889000 秒

## 1. 切分边界

- 边界来源：observed snapshot timestamp quantiles
- 验证集开始：2015-08-02T23:25:42.552000+00:00
- 测试集开始：2015-08-25T22:26:35.328000+00:00
- 主标签：`label_purchase_15m`
- 清除窗口：边界之前15分钟，右端点也排除

## 2. 各集合统计

| 集合 | 快照数 | 正例数 | 正例率 | 开始时间 | 结束时间 |
| --- | ---: | ---: | ---: | --- | --- |
| train | 1,909,113 | 26,233 | 1.3741% | 2015-05-03 11:00:04.384+08 | 2015-08-03 07:10:40.329+08 |
| validation | 408,820 | 5,494 | 1.3439% | 2015-08-03 07:25:42.552+08 | 2015-08-26 06:11:33.911+08 |
| test | 409,145 | 5,265 | 1.2868% | 2015-08-26 06:26:35.328+08 | 2015-09-18 10:44:42.832+08 |

## 3. 排除样本

- 训练—验证边界清除：227
- 验证—测试边界清除：324
- 数据尾部右删失：135
- 边界清除中的正例：15

## 4. 不变量

| 检查 | 结果 |
| --- | --- |
| `assignment_schema_matches_whitelist` | 通过 |
| `one_assignment_per_modeling_snapshot` | 通过 |
| `all_targets_are_observed_and_nonnull` | 通过 |
| `all_three_splits_exist` | 通过 |
| `split_names_are_valid` | 通过 |
| `each_split_has_positive_and_negative_examples` | 通过 |
| `observed_rows_are_assigned_or_purged` | 通过 |
| `train_target_windows_end_before_validation` | 通过 |
| `validation_target_windows_end_before_test` | 通过 |
| `split_timestamps_follow_boundaries` | 通过 |
| `parquet_rows_match_assignments` | 通过 |

输出仅保存 `snapshot_id`、时间、集合名称和15分钟目标。模块5特征保持独立，训练时按 `snapshot_id` 连接并使用56个特征白名单。
