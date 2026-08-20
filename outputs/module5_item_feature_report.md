# 模块 5：时点有效商品属性报告

状态：**PASS**  
生成时间（UTC）：2026-08-17T03:42:21.060152+00:00  
运行时间：10.480 秒

## 1. 结果

- 快照特征行数：2,727,764
- 行为特征：46个
- 商品特征：10个
- 总特征：56个
- categoryid覆盖：2,076,241（76.12%）
- available覆盖：2,199,110（80.62%）
- 同时具备两种属性：1,986,071（72.81%）
- 类别存在但分类树未收录：0（0.00%）
- 输出：`E:\realtime-purchase-intent\data\processed\snapshot_features.parquet`
- 输出大小：132.221 MB

## 2. 连接规则

每个快照只读取同一商品中 `property_timestamp <= snapshot_timestamp` 的最近一条属性。属性恰好在预测时点更新时可以使用；预测之后才出现的属性保持缺失。

最后一次已知属性会持续沿用，并用 `category_age_days` 和 `availability_age_days` 记录其陈旧程度。

## 3. 商品特征

| 序号 | 特征 |
| ---: | --- |
| 1 | `item_category_id` |
| 2 | `item_parent_category_id` |
| 3 | `item_root_category_id` |
| 4 | `item_category_depth` |
| 5 | `item_available` |
| 6 | `is_category_missing` |
| 7 | `is_category_hierarchy_missing` |
| 8 | `is_availability_missing` |
| 9 | `category_age_days` |
| 10 | `availability_age_days` |

## 4. 属性年龄与层级分布

| 统计量 | 数值 |
| --- | ---: |
| `category_age_days_p50` | 48.557 |
| `category_age_days_p90` | 105.105 |
| `category_age_days_p99` | 127.530 |
| `availability_age_days_p50` | 6.934 |
| `availability_age_days_p90` | 92.052 |
| `availability_age_days_p99` | 125.480 |
| `category_depth_p50` | 3.000 |
| `category_depth_p90` | 3.000 |

## 5. 不变量

| 检查 | 结果 |
| --- | --- |
| `one_output_row_per_behavior_snapshot` | 通过 |
| `feature_schema_matches_whitelist` | 通过 |
| `no_future_or_label_columns` | 通过 |
| `property_timestamps_do_not_exceed_snapshot_time` | 通过 |
| `known_tree_categories_have_complete_hierarchy` | 通过 |
| `missing_flags_match_null_values` | 通过 |
| `parquet_rows_match_features` | 通过 |

输出继续采用特征白名单，没有标签、观察期或下一次购买字段。缺失属性保留为 `NULL` 并提供缺失标记，不删除对应快照。若属性中的类别未被分类树收录，则保留原始类别编号，层级字段留空，并用 `is_category_hierarchy_missing` 标记。
