# 模块 3：预测快照与购买标签

## 1. 模块目标

模块 3 从模块 2 的完整事件时间线中筛选符合预测资格的 `view` 和 `addtocart`，使每次实时预测对应一行快照，并构造未来购买标签。

输入：

```text
data/interim/events_sessionized.parquet
```

输出：

```text
data/processed/snapshots_labeled.parquet
```

本模块生成训练目标，但尚未构造模型特征。

## 2. 快照单位

模块 2 中每一条满足 `is_prediction_eligible=True` 的事件生成一行快照：

- `snapshot_id`：模块 3 中从1开始的连续唯一编号；
- `source_event_id`：对应模块 2 的原始清洗事件编号，用于追溯；
- 同一用户在不同时间反复浏览或加购同一商品时，保留多行快照；
- 不合并同一用户—商品—会话轨迹中的多次预测。

模块 2 的真实结果显示共有2,727,764条符合资格的预测事件。模块 3 的真实快照数量应与其完全一致。

## 3. 下一次购买

对快照 `(visitorid, itemid, t)`，查找同一用户购买同一商品的最早时间 `purchase_time`，要求：

```text
purchase_time > t
```

购买恰好发生在 `t` 时不算未来购买。脚本先把事件压缩到“用户—商品—唯一时间戳”层面，再使用严格位于当前时间戳之后的窗口寻找下一次交易，避免同一毫秒的人工事件排序改变结果。

下一次购买可以发生在当前会话结束之后。标签时间窗口独立于会话边界；会话只负责组织预测状态和购买后预测资格。

## 4. 标签窗口

统一使用区间：

```text
(t, t + horizon]
```

生成五组标签：

| 标签 | 时间范围 | 用途 |
| --- | --- | --- |
| `label_purchase_5m` | `(t, t+5分钟]` | 敏感性分析 |
| `label_purchase_15m` | `(t, t+15分钟]` | 主标签 |
| `label_purchase_30m` | `(t, t+30分钟]` | 敏感性分析 |
| `label_purchase_1h` | `(t, t+1小时]` | 敏感性分析 |
| `label_purchase_2h` | `(t, t+2小时]` | 敏感性分析 |

严格晚于 `t` 且恰好位于窗口右端的购买计为正例。

## 5. 数据尾部与右删失

原始数据的最大事件时间作为观察终点 `dataset_end`。

对于窗口 `horizon`：

- 如果 `t + horizon <= dataset_end`，该快照可以完整观察；
- 如果 `t + horizon > dataset_end`，无法确认用户之后是否购买，标签设为 `NULL`；
- 每个窗口分别生成 `is_observed_*` 字段；
- 右删失快照不参与对应窗口的训练和评价。

这避免把“数据已经结束”误判为“用户没有购买”。

## 6. 输出中的未来信息

以下字段包含预测时点之后的信息：

- `next_purchase_timestamp_ms`
- `next_purchase_time_utc`
- `milliseconds_to_next_purchase`
- 所有 `label_purchase_*`
- 所有 `is_observed_*`

它们只能用于标签审计、样本筛选和训练目标，不能进入模型特征。后续特征模块必须使用明确的特征白名单，不能直接把整个标签表交给模型。

## 7. 运行方式

当前电脑已经可以直接使用 Python 3.14 和 DuckDB，运行：

```powershell
cd E:\realtime-purchase-intent
python -m unittest discover -s tests -v
python src\build_labels.py
```

如果确认需要覆盖已经生成的派生文件：

```powershell
python src\build_labels.py --overwrite
```

## 8. 验收文件

- `data/processed/snapshots_labeled.parquet`
- `outputs/module3_label_report.json`
- `outputs/module3_label_report.md`

验收要求：

- 快照数等于模块 2 的合格预测事件数；
- `snapshot_id` 唯一且连续；
- 下一次购买严格晚于快照时间；
- 每个窗口的正例数与负例数之和等于可观察样本数；
- 右删失标签全部为 `NULL`；
- 标签随窗口扩大保持单调；
- 输出Parquet行数与审计行数一致；
- 报告状态为 `PASS`。
