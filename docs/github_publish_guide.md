# GitHub公开发布说明

## 1. 公开范围

公开：

- `src/`、`tests/`、`configs/`；
- `docs/`与README；
- `reports/figures/`；
- `outputs/`中的小型JSON和Markdown报告；
- 体积允许的最终LightGBM和校准器文件。

排除：

- Kaggle原始CSV；
- 中间数据和全部Parquet；
- 虚拟环境、IDE配置和缓存；
- 模块更新压缩包；
- 密钥、环境变量和日志。

## 2. 发布前检查模型大小

```powershell
cd E:\realtime-purchase-intent

Get-Item `
  models\lightgbm_raw.txt, `
  models\probability_calibrator.joblib |
Select-Object Name, Length
```

单个文件低于20MB通常适合直接提交；20–95MB需要确认是否确有必要；达到95MB时不要通过普通Git提交。

## 3. 初始化仓库

```powershell
git init -b main
git config user.name "你的GitHub用户名"
git config user.email "你的GitHub邮箱"
git add .
git status
```

在`git status`中确认没有出现原始CSV、任何Parquet、`.venv`或项目更新zip。

## 4. 自动检查暂存文件

仓库中的`.gitattributes`将Python、Markdown和JSON固定为LF，并将模型、校准器和PNG标记为非文本文件。这样Windows不会把模型文件的换行转换成CRLF，从而保证校准器绑定的模型SHA-256在克隆后仍然一致。

首次加入该文件后，重新按仓库规则暂存全部文件：

```powershell
git add .gitattributes
git add --renormalize .
```

可以检查关键属性：

```powershell
git check-attr text -- models/lightgbm_raw.txt
git check-attr eol -- src/inference.py
```

预期第一条显示`text: unset`，第二条显示`eol: lf`。

```powershell
.\.venv\Scripts\python.exe scripts\check_public_repo.py
```

只有输出`Public repository check: PASS`后再提交。模型文件或最终报告缺失只会产生WARNING，由发布者决定是否公开；数据、Parquet、压缩包或超大文件会导致FAIL。

## 5. 首次提交和推送

```powershell
git commit -m "Complete real-time purchase intent prediction pipeline"
```

在GitHub网页创建名为`realtime-purchase-intent`的空Public仓库，不要再次创建README或`.gitignore`。然后执行：

```powershell
git remote add origin https://github.com/你的用户名/realtime-purchase-intent.git
git remote -v
git push -u origin main
```

Windows一般通过浏览器或Git Credential Manager完成登录，不要在命令或代码中写入访问令牌。

## 6. 上传后人工验收

- GitHub首页能够显示完整README和三张图；
- README内部文档链接有效；
- 仓库中不存在原始数据和Parquet；
- 模型卡明确说明用途和限制；
- 最终指标与模块10报告一致；
- 克隆仓库后能够安装依赖并运行单元测试；
- 冻结模型在克隆后仍能通过校准器的SHA-256校验；
- 仓库描述没有声称已部署生产级实时服务。

## 7. 许可证

当前项目不自动附加开源许可证。公开可见不等于允许他人复制和再发布。若希望允许复用，可在确认个人选择后增加MIT License；若仓库主要用于作品展示，可以暂时不添加许可证。
