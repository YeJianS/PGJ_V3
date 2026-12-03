# 从旧项目迁移资源的说明

旧项目：`D:/Ai_projects/CAT_pgj_v2`（下文记作 `OLD`）。Gitee `https://gitee.com/ye-jiansheng-cy/cat-pgj.git`，2026-12-03 HEAD `3c2cfd7`，工作区另有 19 处未提交改动，**不要在旧目录执行 reset、clean 或提交**。

更早的退役目录：`D:/Ai_projects/CAT_pgj`（下文记作 `OLDER`），里面保存着作业本扫描件和课标原件。

旧数据端：服务器 `/srv/pgj`。12 月 3 日运行 `e33f5cb`，共享数据在 `/srv/pgj/app/data`，经 Caddy 反代到本机回环 8766。登录与发布流程见 `OLD/docs/部署与更新流程.md`。V3 不修改旧服务器。

## 1. 迁移规则

1. **按需复制，只读旧项目。** 哪个阶段需要再复制，不要整目录搬运。
2. **私有资料只放进 V3 的 `data/`**（已被 Git 忽略），包括照片、金标、数据库、名单和密钥。
3. **每次复制都登记到 `data/MANIFEST.md`**：来源路径、目标路径、文件数、用途，照片和金标还要记 SHA-256。
4. **代码只作参考、重写，不整模块复制**，除非本文件明确标注“可整体迁移”。旧代码依赖 `cat_v2` 的大量内部模块，直接拷贝会把旧复杂度带回来。
5. **复制后核对数量和摘要。** 照片按 SHA-256 命名，复制后可以用 `Get-FileHash` 抽查。

复制示例（PowerShell，在 `D:/Ai_projects/PGJ_V3` 下执行）：

```powershell
$OLD = 'D:/Ai_projects/CAT_pgj_v2'
robocopy "$OLD/data/v2/benchmark-20261124/gold" data/benchmark/gold-draft /E
robocopy "$OLD/data/v2/benchmark-20261124/gold-reviewed" data/benchmark/gold-reviewed /E
Copy-Item "$OLD/data/v2/benchmark-20261124/development-reviewed-02.json" data/benchmark/
```

## 2. 阶段 0 必需：决定性对照试验

### 2.1 基准清单与金标

| 资源 | 位置 | 说明 |
| --- | --- | --- |
| 开发组清单（最新） | `OLD/data/v2/benchmark-20261124/development-reviewed-02.json` | schema `cat-v2-decision-benchmark-v1`，共 22 例。每例有 `label`、`page`、`photo_sha256`、`gold.path`、`question.path`（旧流水线结果）、`baseline.path` 和 `workspace`。路径相对于 `OLD/data/v2/`。 |
| 逐格金标（草稿） | `OLD/data/v2/benchmark-20261124/gold/*.json` | 22 份：H01–H05、P45-1/2/3/R03、P46-1/2/3、P48-1/2/3、P49-1/2/3、P50-N01/N03/S16/S18。格式为 `fields.<格号> = {literal, exact_literal, status, verdict}`，即学生原样写法和对错判定。 |
| 逐格金标（修订） | `OLD/data/v2/benchmark-20261124/gold-reviewed/*.json` | 7 份修订：P45-1、P45-2、P45-R03、P46-3、P48-2、P50-N03、P50-S18。以清单中 `gold.path` 指向的版本为准。 |
| 金标限制 | — | 由助手对照原图起草，只有看不清的格经用户确认，不是任课教师逐格核定。 |
| 封存组候选 | `OLD/data/v2/benchmark-20261124/holdout-metadata.json` | 22 个候选（目标是至少 30 个），只含元数据和照片摘要。**阶段 1 验收前不看结果、不调参。** |
| 旧流水线各阶段回放 | `OLD/data/v2/benchmark-20261124/baseline.json`、`reviewed-stage1…4.json`、`reviewed-cross-page-v6.json` | 作对照基线；最新的是 `reviewed-cross-page-v6.json` 或 `reviewed-stage4.json`。 |
| 旧回放工具 | `OLD/scripts/v2/benchmark.py`、`OLD/data/v2/benchmark-20261124/freeze.py` | 只参考计分口径（判定率分母为已作答格，误判率分母为已判格），不迁移代码。 |
| 判定层计划与回归样本 | `OLD/docs/v2/DECISION_LAYER_PLAN_20261124.md` | 背景数据和回归样本出处。 |

### 2.2 22 张开发组照片的实际位置

照片按内容 SHA-256 命名，没有扩展名，均为 JPEG，小于 500 KB。以下路径均相对 `OLD/data/v2/`，已于 2026-12-03 按 `photo_sha256` 逐一找到：

| 案例 | 所在目录（文件名就是 `photo_sha256`） |
| --- | --- |
| P45-1、P45-2、P45-3、P48-1/2/3、P49-1/2/3 | `cross-page-grading-20261124/data/v2/assets/` |
| P46-1、P46-2、P46-3 | `collector/spool/assets/` |
| P50-N01 | `question-handwriting-20261124/data/v2/assets/` |
| P50-N03、P50-S16、P50-S18、H01–H05 | `geometry-review-20261126/window-gate/data/v2/assets/` |
| P45-R03 | `digit-screen-20261118/root/data/v2/assets/` |

快速重新定位（例如清单更新后）：

```powershell
$OLD = 'D:/Ai_projects/CAT_pgj_v2'
$j = Get-Content "$OLD/data/v2/benchmark-20261124/development-reviewed-02.json" -Raw | ConvertFrom-Json
foreach ($c in $j.cases) {
  Get-ChildItem "$OLD/data/v2" -Recurse -File -Filter $c.photo_sha256 | Select-Object -First 1 |
    ForEach-Object { "$($c.label) $($_.FullName)" }
}
```

### 2.3 每页答案表与评分规则

- 每个案例的旧运行目录（清单 `question.path` 所在目录）下的 `job.json` → `artifacts.rubric.rules`，记录了当时冻结的评分规则：接受答案（`accepted`）、依据（`basis`）等。V3 可以由此生成 P45–P50 的答案表。
- 同目录的 `manifest.json` 记录了所用审核版本和输入摘要。
- 目前最权威的已审核页（含 11–12 月重拍的底页、P51–P55 和《经典练习》）在旧服务器数据库 `/srv/pgj/app/data` 中。需要时经用户同意导出只读副本，不在服务器上修改。

### 2.4 模型访问

| 资源 | 位置 | 说明 |
| --- | --- | --- |
| 密钥 | `OLD/.env` | 手工把需要的键复制到 V3 的 `.env`，不要打印或提交。旧键名有 `CAT_VLM_*`（百炼 Token Plan）、`CAT_V2_QWEN_VL_OCR_API_KEY`（按量 DashScope）、`CAT_V2_GLM_OCR_API_KEY`、`CAT_V2_BAIDU_OCR_*`。 |
| 条款提醒 | `OLD/.env.example` 注释 | 个人 Token Plan 排除自定义后端和自动批量调用，正式批量须用按量计费的密钥。 |
| 调用代码参考 | `OLD/src/cat_v2/infrastructure/ocr/qwen_reading.py`、`qwenocr.py` | 参考请求格式、超时、费用估算和“未完成请求不重发”的处理方式，V3 自行实现精简客户端。 |

## 3. 教学内容与判分惯例

| 资源 | 位置 | 说明 |
| --- | --- | --- |
| 课标知识点与核心素养词表 | `OLD/src/cat_backend/seed/curriculum-g2a.json`、`curriculum-g3.json` | 二年级上册，以及三年级上、下册（各 18 个候选知识点）和 11 项小学核心素养。**可整体迁移**（数据文件）。 |
| 判分惯例 | `OLD/src/cat_v2/application/grading_conventions.py`、`answer_canonical.py` | 省略答句、拼音单位、因数顺序、LaTeX 和乘号统一、预印前缀扣除等口径；V3 重写为统一的规范化模块，用这些例子写测试。 |
| 二年级作业本扫描件 | `OLDER/data/references/workbook-candidate/目录.pdf`（文件夹沿用旧名，内容是用户的实物扫描）、`OLDER/data/references/workbook-user-2026/` | ISBN 978-7-231-00208-9，2025 年 8 月第 1 版，2026 年 7 月第 2 次印刷，73 页。可用于由空白页起草答案表。 |
| 页目录 | `OLDER/data/templates/catalog-user-2026.json` | 页码和来源对应关系。 |
| 课标原件 | `OLDER/data/references/math-standard-2022.pdf` | 义务教育数学课程标准（2022 年版）。 |
| 隔离资料 | `OLDER/data/templates/catalog-candidate.json` 等旧网络候选 | **不要使用**，因第 33 页内容不符已隔离。 |

## 4. 真实书写现象（作为测试用例来源）

下面这些旧记录描述了实拍中遇到的学生书写现象和错例。只取其中的样本和现象，不迁移对应的修补代码：

- `OLD/docs/v2/P53_P54_WRITING_SPACES_20261130.md`：两步口算的中间数写在算式上方、出框书写、外扩裁进邻题。
- `OLD/docs/v2/P50_P51_PENDING_20261127.md`：贴框和出框数字、配对方框、多行口算。
- `OLD/docs/v2/REVIEW_CROP_ROOT_CAUSE_20261126.md`：识别输入截断、短答被当成空白、等价解答因排版被退回。
- `OLD/docs/v2/PLAN.md` 的“11 月 30 日 206 班第 53 页批改核查”和“第 53 页五份作业按审核框逐格直读”两节：合法换序、“3×9＝39”、巧克力题“2”被读成“①”。
- `OLD/docs/范围收紧与稳定性优先.md`：教师已批作业只归档的规则（D39）。

## 5. 阶段 2 才需要：采集端与教师端

| 资源 | 位置 | 说明 |
| --- | --- | --- |
| 采集端 | `OLD/src/cat_collector/`（`czur.py` 成者 ET28 Plus 适配，`automatic.py`、`presence.py`、`calibration.py` 自动采集与空台标定，`paging.py`、`page_processing.py` 分页，`identity.py` 学号，`storage.py`、`recovery.py`、`retention.py` 缓存与恢复，`ota.py`） | 已在真实教室运行。迁移时先读 `OLD/docs/采集端实现与验证.md`、`自动采集节奏实现与实测.md`、`双页批阅与免点击采集实现.md`、`带圈学号身份识别与采集.md`、`采集端静默OTA.md`。能否整体迁移，到阶段 2 再评估与 `cat_v2` 的耦合程度后决定。 |
| 采集缓存核心 | `OLD/src/cat_poc/capture.py`、`core.py` | 采集队列和重试。 |
| 采集机私有配置 | `OLD/data/v2/collector/`（`czur-api-key.txt`、`maintenance-key.txt`、各类 `.crt`、`empty-table-calibration.json`、`collector.sqlite3`） | 含密钥，**只在需要时手工复制，不进 Git**。 |
| N150 维护包 | `OLD/data/v2/n150-support/` | 离线 SSH 安装包和脚本。 |
| 采集端启动脚本 | `OLD/scripts/start_collector.ps1`、`install_collector_*.ps1`、`prepare_collector_voice.ps1` | 参考。 |
| 数据端账号、名单、资源目录 | `OLD/src/cat_backend/`；文档 `OLD/docs/教师账号与分册权限.md`、`作业资源归属与班级选用规则.md`、`学生名单与采集前台.md` | 权限规则沿用；代码视阶段 2 的部署决定再定。 |
| 部署 | `OLD/docs/部署与更新流程.md`、`部署架构与角色边界.md` | 服务器目录结构、发布和回滚方式。 |
| 本地 OCR 权重 | `OLD/data/v2/models/rapidocr-v5/`（约 165 MB） | 只有决定保留本地 OCR 作辅助时才需要。 |

## 6. 不迁移

- 框优先识别链路：`OLD/src/cat_v2/application/printed_*.py`（约 30 个）、`infrastructure/ocr/workbook51_slots.py`、`short_answers.py`、`registered_recovery.py`、`reviewed_window_readings.py` 等几何归位和多路识别的拼凑逻辑。
- 多识别后端共识（百度、GLM、Qwen OCR、Rapid、Paddle、PP-OCR）。
- 底页框选审核工作区（`infrastructure/review/` 等），以及它把答案和标签绑在几何结构上的数据模型。
- 旧流水线日志式文档：`OLD/docs/v2/PLAN.md`（543 KB）、`MODULES.md`、`MAINLINE_PROGRESS.md`、`OLD/progress.md`。需要查历史时直接去旧目录读，不复制。
- `OLD/data/v2/deploy-*`、`nov19-*`、`review-round-*` 等过程性目录。
