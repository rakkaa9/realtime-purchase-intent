# 模块 2：事件清洗与会话构造报告

状态：**PASS**  
生成时间（UTC）：2026-08-17T02:38:26.156966+00:00  
运行时间：2.263 秒

## 1. 处理结果

- 原始事件：2,756,101
- 清洗后事件：2,755,641
- 删除的完全重复事件：460
- 用户：1,407,580
- 商品：235,061
- 15 分钟会话：1,809,161
- 预测触发事件：2,733,184
- 符合预测资格的事件：2,727,764
- 因本会话已购买当前商品而排除：5,420

| 事件类型 | 行数 |
| --- | ---: |
| view | 2,664,218 |
| addtocart | 68,966 |
| transaction | 22,457 |

## 2. 已执行规则

- 只删除五个原始字段完全一致的重复行。
- 相邻时间戳间隔小于或等于 15 分钟时属于同一会话，超过时开启新会话。
- 会话在用户层级构造，浏览、加购和交易事件均参与时间间隔计算。
- 同一时间戳的其他事件不被视作当前事件的历史。
- `view` 和 `addtocart` 是预测触发事件，`transaction` 只用于记录购买状态。
- 当前会话中严格早于当前时点已经购买当前商品时，该触发事件不再具有预测资格。

## 3. 边界与同时间戳审计

- 恰好等于会话阈值的相邻时间点：0
- 大于会话阈值的相邻时间点：401,581
- 用户同时间戳多事件组：2,143
- 同时间戳包含不同事件类型的组：12

| 不变量 | 结果 |
| --- | --- |
| `row_accounting` | 通过 |
| `one_start_per_session` | 通过 |
| `boundary_at_or_below_stays_in_session` | 通过 |
| `boundary_above_starts_new_session` | 通过 |
| `purchase_eligibility_uses_strictly_earlier_time` | 通过 |
| `parquet_rows_match_cleaned_rows` | 通过 |
| `event_id_is_unique_and_contiguous` | 通过 |

## 4. 输出

- 文件：`E:\realtime-purchase-intent\data\interim\events_sessionized.parquet`
- 大小：68.683 MB
- 内容：类型转换、去重、会话编号和预测资格标记后的完整事件。

本模块没有创建购买标签、模型特征或训练样本。`same_timestamp_event_count` 只用于审计，不能把同时间戳的其他事件当作已知历史。
