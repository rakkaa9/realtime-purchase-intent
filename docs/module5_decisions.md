# 模块 5：时点有效商品属性

## 1. 模块目标

模块 5 把商品类别、品类层级和可售状态连接到模块 4 的行为特征中，形成完整快照特征表。

数据来源：

- `data/processed/snapshot_behavior_features.parquet`
- `data/raw/item_properties_part1.csv`
- `data/raw/item_properties_part2.csv`
- `data/raw/category_tree.csv`

输出：

- `data/processed/snapshot_features.parquet`

## 2. 为什么只使用两类商品属性

原始商品表有1,104种属性，大部分以匿名编号表示，业务含义不可解释。第一版只使用语义明确的：

- `categoryid`：商品所属品类；
- `available`：商品当时是否可售。

其余匿名属性暂不进入模型，避免在不知道含义的情况下制造高维稀疏特征。后续若模型需要进一步提升，可把匿名属性作为独立实验，而不影响主流程的解释性。

## 3. 时点有效连接

对于商品 `itemid` 在预测时点 `t` 的快照，分别查找：

```text
最近一条 categoryid，要求 property_time <= t
最近一条 available，要求 property_time <= t
```

属性恰好在 `t` 更新时允许使用。发生在 `t` 之后的属性不会向前填充。

最后一次已知值会持续使用，并记录：

- `category_age_days`
- `availability_age_days`

模型可以据此识别过旧属性。连接完成后必须保证属性年龄不为负数。

## 4. 品类层级

根据 `category_tree.csv` 为当前品类生成：

- 当前类别 `item_category_id`；
- 直接父类别 `item_parent_category_id`；
- 根类别 `item_root_category_id`；
- 类别深度 `item_category_depth`。

类别、父类别和根类别在后续模型中按类别变量处理，不能当作连续数值理解。例如类别编号100不代表比类别编号20更大。

## 5. 缺失属性

商品没有历史属性或属性首次出现晚于快照时点时：

- 属性值保留为 `NULL`；
- `is_category_missing=True`；
- 若 `categoryid` 存在但不在分类树中，保留原始类别编号，父类、根类和深度留空，并令 `is_category_hierarchy_missing=True`；
- `is_availability_missing=True`；
- 不删除快照；
- 不读取该商品未来才出现的属性。

模块 1 已发现商品属性的时间范围短于事件范围，因此缺失是预期现象。缺失本身也可能包含信息。

## 6. 最终商品特征

新增10个特征：

1. `item_category_id`
2. `item_parent_category_id`
3. `item_root_category_id`
4. `item_category_depth`
5. `item_available`
6. `is_category_missing`
7. `is_category_hierarchy_missing`
8. `is_availability_missing`
9. `category_age_days`
10. `availability_age_days`

与模块 4 的46个行为特征合并后，共56个候选特征。

## 7. 运行与验收

```powershell
cd E:\realtime-purchase-intent
python -m unittest discover -s tests -v
python src\build_item_features.py
```

如需确认覆盖已有派生文件：

```powershell
python src\build_item_features.py --overwrite
```

验收文件：

- `data/processed/snapshot_features.parquet`
- `outputs/module5_item_feature_report.json`
- `outputs/module5_item_feature_report.md`

验收要求：

- 每个行为特征快照保留一行；
- 所有商品属性时间不晚于预测时间；
- 分类树自身必须能完整展开；属性中未被分类树收录的类别须保留并明确标记；
- 缺失标记与空值一致；
- 输出只包含标识字段和56个候选特征；
- 不含标签或未来购买字段；
- 报告状态为 `PASS`。
