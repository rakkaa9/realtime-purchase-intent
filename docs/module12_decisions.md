# 模块 12：GitHub公开整理

## 1. 模块目标

模块12将模块0–11的真实结果整理为可公开阅读、可复现和可检查的GitHub项目。本模块不训练模型、不修改测试结果，也暂不制作简历材料。

## 2. README主线

GitHub首页按照以下顺序组织：

1. 项目解决什么问题；
2. 封存测试集的最终结果；
3. Top-K排序的业务含义；
4. X/Y和实时预测时点；
5. 数据、特征、训练、校准、测试和推理流程；
6. 概率校准与时间稳定性；
7. 环境、数据放置和完整复现命令；
8. 冻结模型推理方法；
9. 适用范围与限制。

README没有使用生产部署、因果提升或线上延迟等未经验证的表述。

## 3. 结果图表

`src/generate_figures.py`只读取模块10的真实JSON报告，生成：

- `reports/figures/top_k_business_value.png`：Top 1%、5%、10%的Precision、购买覆盖率和Lift；
- `reports/figures/probability_calibration.png`：10等频箱预测概率与观察购买率；
- `reports/figures/time_stability.png`：五个连续测试时间片的AUC、AP和基础购买率。

图表不包含人工模拟或补齐的数据。重新生成需要开发依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe src\generate_figures.py
```

## 4. Git公开边界

`.gitignore`允许提交：

- 代码、测试、配置和文档；
- 小型JSON/Markdown报告；
- 最终三张PNG；
- 体积允许的`lightgbm_raw.txt`和`probability_calibrator.joblib`。

明确排除：

- 原始CSV；
- 全部Parquet；
- `.venv`、缓存和IDE文件；
- zip、日志、环境变量和密钥文件。

`.gitattributes`统一源码和文档的LF换行，并将LightGBM模型、校准器和PNG标记为非文本文件。该规则保证Windows检出时不会改变冻结模型的原始字节和SHA-256。

## 5. 发布检查

初始化Git并执行`git add .`后运行：

```powershell
.\.venv\Scripts\python.exe scripts\check_public_repo.py
```

脚本检查暂存和跟踪文件中的数据文件、Parquet、压缩包、私有目录、超大文件及必需公开文件。模型或最终JSON未提交时给出WARNING；违反公开边界时返回FAIL。

## 6. 模块验收

- README中的最终指标与模块10一致；
- 三张图均来自模块10报告并通过视觉检查；
- 模型卡、项目实现主线和发布说明链接有效；
- 原始数据、Parquet和更新压缩包被忽略；
- 公开检查脚本能够在暂存文件上运行；
- 公开检查脚本确认模型、校准器和结果图已设置非文本属性；
- 未添加未经用户确认的开源许可证；
- 未制作简历内容；
- 没有改变模型、特征、校准器或测试结论。
