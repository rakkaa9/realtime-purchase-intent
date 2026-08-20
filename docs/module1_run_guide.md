# 模块 1：原始数据理解与质量检查

## 本模块要回答什么

模块 1 只确认四份 Retailrocket 原始数据是否足以安全进入后续处理，不创建标签、特征或模型。

主要检查：

- 四个文件是否存在，字段名是否与公开数据集一致；
- 事件、用户、商品、交易和时间范围的基本规模；
- 非法标识符、非法时间戳、异常事件类型和交易字段不一致；
- 完全重复事件、用户同一时间戳多事件，以及交易与预测触发事件同时间戳的情况；
- 用户相邻行为间隔分布，以及使用 10、15、30 分钟阈值时的估计会话数；
- 两份商品属性表合并后的重复、冲突、重要属性变化和事件商品覆盖率；
- 品类树的重复节点、缺失父节点、自环和环路。

## 为什么使用 DuckDB

`item_properties_part1.csv` 和 `item_properties_part2.csv` 较大。脚本先由 DuckDB 读取并暂存，再执行聚合检查，避免用 Python 一次性把整个文件放入内存。原始 CSV 只读，不会被修改。

## Windows 运行步骤

在 PowerShell 中进入项目根目录：

```powershell
cd E:\realtime-purchase-intent
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe src\inspect_data.py --data-dir data\raw --output-dir outputs
```

若机器内存较小，可以限制 DuckDB 的内存并减少线程：

```powershell
.\.venv\Scripts\python.exe src\inspect_data.py --memory-limit 2GB --threads 2
```

默认内存上限为 4GB，最多使用 8 个线程。中间溢写目录为 `data/interim/duckdb_temp/`，运行时需为它预留磁盘空间。

## 输出文件

- `outputs/data_profile.md`：人工阅读的质量报告；
- `outputs/data_profile.json`：后续代码可读取的完整检查结果。

状态含义：

- `PASS`：没有发现错误或警告；
- `PASS_WITH_WARNINGS`：可以继续分析，但模块 2 必须明确处理警告项；
- `ERROR`：存在会让清洗、时序连接或标签构造不可靠的问题，先不要进入模块 2。

脚本遇到 `ERROR` 时仍会写出报告，并以退出码 1 结束；文件缺失、表头错误或运行错误使用退出码 2。

## 本模块的验收方式

运行完成后，把以下两个小文件发回：

1. `outputs/data_profile.md`
2. `outputs/data_profile.json`

我们根据真实结果逐项决定模块 2 的重复处理、同时间戳顺序、字段类型和会话构造规则。在看到真实报告前，不预设清洗结论。
