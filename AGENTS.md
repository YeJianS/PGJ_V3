# Repository Guidelines（PGJ V3）

PGJ V3 是课堂作业本采集批改系统的新一代项目，2026-12-03 从旧项目 `D:/Ai_projects/CAT_pgj_v2` 复盘后新开。

## 接手先读

1. [docs/PLAN.md](docs/PLAN.md)：目标、已确认根因、设计原则、阶段与当前状态。**唯一的计划与状态入口。**
2. [docs/MIGRATION.md](docs/MIGRATION.md)：需要旧项目资源时，从这里找位置和复制方法。

## 硬性约束

- 旧项目 `D:/Ai_projects/CAT_pgj_v2`、`D:/Ai_projects/CAT_pgj` 和旧服务器 `/srv/pgj` 只读；不在旧目录执行 reset、clean、提交或部署。
- 学生照片、姓名、金标、数据库、名单和密钥只放在被忽略的 `data/` 与 `.env`，不进 Git，不在输出中打印密钥。
- 模型调用按实验设定额度执行，先经用户确认模型和预算；未完成的请求不盲目重发；费用写入实验记录。
- 不自动确认教师审核；未经用户同意不部署、不改服务器数据。
- 封存验收组在正式验收前不看结果、不调参。
- 不为单页写专用代码；新增判定规则须先在基准集上证明可推广。
- 任何影响判分的改动，合入前必须跑固定基准集和回归样本（PLAN 第 6 节），并报告逐格变化。

## 文档纪律

- `docs/PLAN.md` 只写决策、阶段和状态，保持精简；状态变化时更新第 9 节表格，不追加流水账。
- 每次实验或验收写成 `docs/experiments/YYYY-MM-DD_主题.md`：目的、输入（含摘要）、方法、结果数字（分子／分母）、费用、结论、限制。
- 本文件只放长期有效的规则，不写实施记录。
- 文档使用 UTF-8 中文，写明单位和分母。

## 结构与命令

- `src/pgj/`：源码；`tests/`：unittest；`scripts/`：一次性或运维脚本；`data/`：私有数据（忽略）。

```powershell
uv sync
uv run python -m unittest discover -s tests -v
```

## 提交

- 提交信息用英文祈使句，如 `docs: add phase 0 experiment record`、`feat: add answer key schema`。
- 推送远端前先确认远端已配置并经用户同意。
