# 模块 2：事件清洗与会话构造

## 1. 模块目标

模块 2 把 `events.csv` 转换为类型明确、去除完全重复行、带有15分钟会话编号和预测资格标记的 Parquet 文件。

本模块不创建购买标签、模型特征或训练集。

## 2. 决策依据

模块 1 的真实数据检查结果为 `PASS_WITH_WARNINGS`：

- 原始事件共 2,756,101 行；
- 存在 460 条完全重复事件，分布在458个重复组；
- 没有空关键字段、非法标识符或异常事件类型；
- 没有交易与预测触发事件共享用户时间戳的情况；
- 15分钟规则下估计会话数为1,809,161。

唯一警告是完全重复事件，因此本模块采用最小清洗原则。

## 3. 去重规则

当以下五个原始字段全部一致时，只保留一行：

- `timestamp`
- `visitorid`
- `event`
- `itemid`
- `transactionid`

以下情况不得合并：

- 同一用户在不同时间重复浏览同一商品；
- 同一用户在同一时间与不同商品交互；
- 同一用户在同一时间发生内容不同的事件；
- 同一用户在同一会话内多次浏览或加购当前商品。

这些行为可能对应不同的实时预测快照。

## 4. 字段类型

- `timestamp_ms`、`visitorid`、`itemid`、`transactionid` 使用64位整数；
- `event` 保留为字符串，只允许 `view`、`addtocart`、`transaction`；
- 同时生成 UTC 时间字段，便于人工检查；
- `event_priority` 只用于得到稳定的文件顺序：`view=1`、`addtocart=2`、`transaction=3`。

`event_priority` 不代表同一毫秒内真实发生顺序，后续不能据此把同时间戳的其他事件当作历史。

## 5. 同时间戳规则

会话在“用户—唯一时间戳”层面计算。用户同一时间戳的所有事件必然进入同一会话。

对时点 `t` 的预测：

- 当前事件自身可见；
- 时间戳严格小于 `t` 的事件属于历史；
- 同一用户在时间戳 `t` 的其他事件不视为已经发生的历史。

该规则避免人为排序导致线上无法复现的信息进入特征。

## 6. 会话规则

对每位用户按唯一时间戳升序排列：

- 第一条时间记录开启新会话；
- 与上一时间戳间隔小于或等于15分钟时，沿用当前会话；
- 间隔超过15分钟时，开启新会话；
- `view`、`addtocart` 和 `transaction` 均参与会话时间间隔计算；
- 完全重复事件在会话计算前删除。

`session_number` 从每位用户的1开始，`session_id` 使用 `visitorid_session-number`，在当前数据中唯一。

## 7. 预测资格

- `view` 和 `addtocart` 是预测触发事件；
- `transaction` 不触发预测；
- 如果当前会话中严格早于当前时间戳已经购买当前商品，则当前事件不再具有预测资格；
- 同一时间戳的购买不算“严格早于”，符合模块0中购买时点 `t` 不进入标签的边界；
- 购买商品A不会影响商品B的预测资格；
- 新会话重新开始判断资格。

本模块只生成 `is_prediction_trigger` 和 `is_prediction_eligible` 标记。真正的样本行与15分钟标签在后续模块构造。

## 8. 输出字段

`data/interim/events_sessionized.parquet` 包含：

- `event_id`
- `timestamp_ms`
- `event_time_utc`
- `visitorid`
- `event`
- `event_priority`
- `itemid`
- `transactionid`
- `session_number`
- `session_id`
- `session_start_timestamp_ms`
- `session_start_time_utc`
- `milliseconds_since_session_start`
- `same_timestamp_event_count`
- `is_prediction_trigger`
- `is_prediction_eligible`

没有写入会话结束时间、最终会话长度、最终事件数或下一次行为时间，防止后续误用未来信息。

## 9. 运行与验收

首次运行：

```powershell
.\.venv\Scripts\python.exe src\build_sessions.py
```

如果此前已经生成过输出并确认需要重建：

```powershell
.\.venv\Scripts\python.exe src\build_sessions.py --overwrite
```

验收文件：

- `data/interim/events_sessionized.parquet`
- `outputs/module2_session_report.json`
- `outputs/module2_session_report.md`

报告中所有不变量必须显示为通过，状态必须为 `PASS`。
