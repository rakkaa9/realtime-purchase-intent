# 模块 4：实时行为特征报告

状态：**PASS**  
生成时间（UTC）：2026-08-17T03:16:18.327467+00:00  
运行时间：14.653 秒

## 1. 结果

- 特征行数：2,727,764
- 特征数量：46
- 当前事件为加购：68,345
- 用户首次出现：1,407,519
- 用户—商品首次出现：2,144,558
- 商品首次出现：235,040
- 输出：`E:\realtime-purchase-intent\data\processed\snapshot_behavior_features.parquet`
- 输出大小：93.127 MB

## 2. 时间边界

所有历史计数和时间间隔只使用严格早于当前时间戳的事件。同一时间戳的其他事件不会进入历史。当前事件通过事件类型和“第几次触发”等字段进入特征。

输出没有复制模块 3 的标签、观察期或下一次购买字段。

## 3. 特征分布摘要

| 统计量 | 数值 |
| --- | ---: |
| `session_trigger_index_p50` | 1.000 |
| `session_trigger_index_p90` | 5.000 |
| `session_trigger_index_p99` | 26.000 |
| `user_item_trigger_index_p50` | 1.000 |
| `user_item_trigger_index_p90` | 2.000 |
| `item_prior_event_count_p50` | 17.000 |
| `item_prior_event_count_p90` | 151.000 |
| `session_elapsed_seconds_p50` | 0.000 |
| `session_elapsed_seconds_p90` | 489.713 |

## 4. 特征白名单

| 序号 | 特征 |
| ---: | --- |
| 1 | `current_event_is_addtocart` |
| 2 | `event_hour_utc` |
| 3 | `event_day_of_week_utc` |
| 4 | `same_timestamp_event_count` |
| 5 | `session_elapsed_seconds` |
| 6 | `seconds_since_previous_user_event` |
| 7 | `seconds_since_previous_session_event` |
| 8 | `seconds_since_previous_user_item_event` |
| 9 | `seconds_since_previous_session_item_event` |
| 10 | `session_prior_event_count` |
| 11 | `session_prior_view_count` |
| 12 | `session_prior_addtocart_count` |
| 13 | `session_prior_transaction_count` |
| 14 | `session_prior_trigger_count` |
| 15 | `session_trigger_index` |
| 16 | `session_item_prior_event_count` |
| 17 | `session_item_prior_view_count` |
| 18 | `session_item_prior_addtocart_count` |
| 19 | `session_item_prior_trigger_count` |
| 20 | `session_item_trigger_index` |
| 21 | `user_prior_event_count` |
| 22 | `user_prior_view_count` |
| 23 | `user_prior_addtocart_count` |
| 24 | `user_prior_transaction_count` |
| 25 | `user_prior_trigger_count` |
| 26 | `user_trigger_index` |
| 27 | `user_item_prior_event_count` |
| 28 | `user_item_prior_view_count` |
| 29 | `user_item_prior_addtocart_count` |
| 30 | `user_item_prior_transaction_count` |
| 31 | `user_item_prior_trigger_count` |
| 32 | `user_item_trigger_index` |
| 33 | `item_prior_event_count` |
| 34 | `item_prior_view_count` |
| 35 | `item_prior_addtocart_count` |
| 36 | `item_prior_transaction_count` |
| 37 | `item_prior_trigger_count` |
| 38 | `is_user_first_seen` |
| 39 | `is_user_item_first_seen` |
| 40 | `is_item_first_seen` |
| 41 | `session_has_prior_addtocart` |
| 42 | `session_item_has_prior_addtocart` |
| 43 | `user_item_was_purchased_before` |
| 44 | `user_prior_purchase_rate` |
| 45 | `user_item_prior_purchase_rate` |
| 46 | `item_prior_purchase_rate` |

## 5. 不变量

| 检查 | 结果 |
| --- | --- |
| `one_feature_row_per_snapshot` | 通过 |
| `feature_schema_matches_whitelist` | 通过 |
| `no_future_or_label_columns` | 通过 |
| `counts_and_indices_are_valid` | 通过 |
| `time_differences_are_nonnegative` | 通过 |
| `eligible_rows_have_no_prior_same_session_item_purchase` | 通过 |
| `same_timestamp_events_share_strict_prior_history` | 通过 |
| `parquet_rows_match_features` | 通过 |

本模块只构造行为特征。商品 `categoryid` 和 `available` 将在下一模块按预测时点进行历史有效连接。
