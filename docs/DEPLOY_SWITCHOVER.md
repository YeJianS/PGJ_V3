# PGJ V3 生产部署、Git 同步更新与回滚手册

> 生产主机：`ubuntu@101.43.57.107`  
> 生产域名：`https://pgj.cycat.xyz`（Caddy 反代至 `127.0.0.1:8766`，不改动 `/etc/caddy/pgj.caddy` 及同机其他 `cat@*` 服务）  
> Git 仓库：`https://gitee.com/ye-jiansheng-cy/pgj_v3.git`（`main` 分支）

## 1. 服务器目录规划

| 路径 | 用途 | 维护策略 |
| --- | --- | --- |
| `/srv/pgj/app` | 旧版 V2 程序与数据（4.2G） | 停服后只读保留，作为应急回滚基线 |
| `/srv/pgj/backups/before-question-tags-b4a0d78-20261203` | 旧版最后一个备份 + `pgj-backend.service.v2.bak` | 仅保留此最新备份，历史多余备份已清理 |
| `/srv/pgj/v3/app` | PGJ V3 Git 工作区与 `.venv`、`.env` | 通过 `git pull --ff-only origin main` 同步更新 |
| `/srv/pgj/v3/data` | PGJ V3 独立运行数据（SQLite、原图、配图、高亮缓存） | 独立于 Git 仓库，升级代码不影响数据 |

## 2. 首次部署步骤（Git 同步方式）

### 2.1 拉取代码并创建虚拟环境

```bash
sudo mkdir -p /srv/pgj/v3/data
sudo chown -R pgj:pgj /srv/pgj/v3
sudo -u pgj git clone https://gitee.com/ye-jiansheng-cy/pgj_v3.git /srv/pgj/v3/app
sudo -u pgj python3 -m venv /srv/pgj/v3/app/.venv
sudo -u pgj /srv/pgj/v3/app/.venv/bin/pip install --upgrade pip
sudo -u pgj /srv/pgj/v3/app/.venv/bin/pip install -e /srv/pgj/v3/app
```

### 2.2 配置生产 `.env`（权限 `600`，属主 `pgj:pgj`，严禁入 Git）

在 `/srv/pgj/v3/app/.env` 中写入生产按量计费配置。普通批改使用 `PGJ_VLM_MODEL`。智谱官方聊天接口的 `glm-4.6v`、`glm-4.6v-flashx` 和 `glm-5.3-flash` 使用 `PGJ_GLM_CY_API_KEY`，包括客观题读图、复查和模型基准。口算和定位用的 `glm-ocr` 继续使用 `PGJ_GLM_API_KEY`。其他模型及自定义地址沿用各自凭据。

旧安装缺少 CY 变量时保留原有密钥选择。显式配置为空白时，三个模型初始化会报错，避免静默改用其他账户。换密钥后在队列空闲时重启数据端，核对三个模型用新值且 OCR 保持原值。不要在命令行、日志或健康接口打印凭据。

```ini
PGJ_VLM_ENDPOINT=https://open.bigmodel.cn/api/paas/v4/chat/completions
PGJ_VLM_API_KEY=<智谱按量计费 Key>
PGJ_VLM_MODEL=glm-5.3-flash
PGJ_GLM_API_KEY=<智谱 OCR 原有 Key>
PGJ_GLM_CY_API_KEY=<上述三种智谱模型专用 Key>
PGJ_DRAFTER_MODEL=glm-5.3-flash
```

```bash
sudo chown pgj:pgj /srv/pgj/v3/app/.env
sudo chmod 600 /srv/pgj/v3/app/.env
```

### 2.3 停旧服并只读迁移旧库基础数据（保留原采集端联系）

```bash
sudo cp /etc/systemd/system/pgj-backend.service /srv/pgj/backups/before-question-tags-b4a0d78-20261203/pgj-backend.service.v2.bak
sudo systemctl stop pgj-backend

sudo -u pgj /srv/pgj/v3/app/.venv/bin/python /srv/pgj/v3/app/scripts/import_legacy_data.py \
  --legacy-db /srv/pgj/app/data/backend/cat.sqlite3 \
  --data-dir /srv/pgj/v3/data \
  --default-workbook-id 3S-SX-KTZYB
```

**采集端无缝衔接说明**：
- 脚本以 SQLite `mode=ro` 只读打开旧库，完整保留原教师密码哈希、班级/学生 ID 以及所有有效采集设备的 `token_hash`。
- V3 完整兼容旧采集端协议（`/api/capture-device/roster`、`/api/capture-device/events`），教室采集机 `classroom.json` **无需任何改动**即可继续上传。
- **一机多班共用**。在「管理 → 采集设备 → 改班级」勾选可批改班级，并设置「只写学号时」的归属班。看板配对班对应采集机本地固定名单，须与其 `classroom.json` 一致。只调整作业归属时，沿用原配对班和 Token。
- **选择作业本**。在每个班绑定可用的作业本并指定默认册。学生在页码前写完整前缀时选对应册，留空时选班级默认册。读不清的班号或册名前缀进入教师待处理照片；只有已发布答案表的页才进入正式批改。

### 2.4 切换 systemd 服务并验收

将 `/etc/systemd/system/pgj-backend.service` 更新为：

```ini
[Unit]
Description=PGJ V3 Homework Capture & Grading Backend
After=network.target

[Service]
Type=simple
User=pgj
Group=pgj
WorkingDirectory=/srv/pgj/v3/app
Environment=TZ=Asia/Shanghai
EnvironmentFile=/srv/pgj/v3/app/.env
ExecStart=/srv/pgj/v3/app/.venv/bin/python -m pgj --host 127.0.0.1 --port 8766 --data-dir /srv/pgj/v3/data --proxy-headers
Restart=always
RestartSec=3
NoNewPrivileges=true
PrivateTmp=true

[Install]
WantedBy=multi-user.target
```

### 2.5 生产客观题模式

2026-12-15 起生产机通过 `/etc/systemd/system/pgj-backend.service.d/30-objective-v4.conf` 启用下列覆盖项。基础单元保留原启动参数。仅执行 Git 同步不会在新主机上启用此模式。

```ini
[Service]
ExecStart=
ExecStart=/srv/pgj/v3/app/.venv/bin/python -m pgj --host 127.0.0.1 --port 8766 --data-dir /srv/pgj/v3/data --proxy-headers --objective-only
```

启用前在 V3 虚拟环境安装 `capture` 中的 NumPy 和无界面版 OpenCV，核对 `uv.lock` 的版本和摘要。使用 GLM-4.6V、GLM-5.3-Flash、GLM-4.6V-FlashX 和 GLM-OCR。新作业按量计费，学生端反馈仅表示已覆盖的客观题。连线、作图、开放题等未覆盖内容不计作正确，历史成绩不会自动重批。后台预定位 `--prelocate-reviews` 仍关闭。

首次启动时重载配置并检查服务，已运行的服务修改配置后需重启。

```bash
sudo systemctl daemon-reload
sudo systemctl start pgj-backend
sudo systemctl status pgj-backend --no-pager
sudo -u pgj /srv/pgj/v3/app/.venv/bin/python /srv/pgj/v3/app/scripts/smoke_check.py --base-url http://127.0.0.1:8766
curl -sS https://pgj.cycat.xyz/api/health
```

## 3. 日常 Git 同步更新步骤

本地测试通过并推送到 Gitee `main` 后，核对生产工作区和待部署提交，备份 V3 数据库及服务配置。重启前检查 `capture_events` 没有 `received` 或 `grading`，且 `capture_pages` 没有 `requeued` 或 `processing`。在服务器上执行以下更新。

```bash
sudo -u pgj git -C /srv/pgj/v3/app pull --ff-only origin main
# 仅当 pyproject.toml 依赖有变化时执行：
# sudo -u pgj /srv/pgj/v3/app/.venv/bin/pip install -e '/srv/pgj/v3/app[capture]'
sudo systemctl restart pgj-backend
sudo systemctl show pgj-backend -p ActiveState -p MainPID -p DropInPaths -p NRestarts
sudo grep -zqx -- '--objective-only' "/proc/$(systemctl show pgj-backend -p MainPID --value)/cmdline"
sudo -u pgj /srv/pgj/v3/app/.venv/bin/python /srv/pgj/v3/app/scripts/smoke_check.py --base-url http://127.0.0.1:8766
sudo -u pgj /srv/pgj/v3/app/.venv/bin/python /srv/pgj/v3/app/scripts/smoke_check.py --base-url https://pgj.cycat.xyz
```

## 4. 恢复 V3 普通批改

若只需关闭客观题模式，移出该覆盖项后重启同一 V3 服务。检查队列和目标备份文件名，避免覆盖之前保留的配置。已完成的成绩和审核保留，勿用旧快照覆盖新作业。

```bash
override=/etc/systemd/system/pgj-backend.service.d/30-objective-v4.conf
sudo mv "$override" "$override.disabled-$(date +%Y%m%dT%H%M%S)"
sudo systemctl daemon-reload
sudo systemctl restart pgj-backend
sudo -u pgj /srv/pgj/v3/app/.venv/bin/python /srv/pgj/v3/app/scripts/smoke_check.py --base-url http://127.0.0.1:8766
```

需要连同代码回滚时，先核查数据兼容性。v13 将勾选题的重复数字排除在作答范围外。保留旧回执的修正记录有 `checkbox_correction`，原批策略版本仍可能是 v11 或 v12。v12 无法用旧作答位集合复现这些记录，也可能在新作业中重新要求填数。回退前保留 v13 的范围和回放逻辑。若只需撤销一次范围修正，须先比对逐份摘要、核对新增审核及补批，仅恢复确实需要还原且未发生后续变化的记录。

v12 新增可空列 `submissions.review_plan_json`，整式改判保存在 `field_overrides` 的 `unit:` 前缀记录中。v11 无法读取整组审核，旧接口也可能只处理新版请求中的首空。回退前按下列查询检查，并暂停审核写入，切换版本后刷新已打开的教师页。

```sql
SELECT count(*) FROM field_overrides WHERE field_id LIKE 'unit:%';
SELECT count(*) FROM submissions WHERE review_plan_json IS NOT NULL;
SELECT count(*) FROM submissions WHERE run_json LIKE '%objective-consensus-v12%';
SELECT count(*) FROM submissions WHERE run_json LIKE '%objective-consensus-v13%';
SELECT count(*) FROM submissions WHERE json_type(run_json, '$.checkbox_correction') IS NOT NULL;
SELECT count(*) FROM answer_keys WHERE data_json LIKE '%"answer_groups"%';
```

若已有新版记录，先验证旧代码能否保留其含义，优先保留整式读取逻辑并在新版修复。不要整库覆盖新增数据或按原提交 ID 重存批改。确认兼容后，在工作区干净且已停用覆盖项的情况下切到备份中的 V3 提交，重启并复核服务。后续恢复时切回 `main`，核对依赖和计费授权后恢复覆盖项并重载。

### 4.1 旧版应急方案

旧 `/srv/pgj/app` 与旧数据库只读保留，未同步 V3 后续作业。切回旧服务需另行确认，先移出所有 V3 启动覆盖项。

```bash
sudo cp /srv/pgj/backups/before-question-tags-b4a0d78-20261203/pgj-backend.service.v2.bak /etc/systemd/system/pgj-backend.service
sudo systemctl daemon-reload
sudo systemctl restart pgj-backend
curl -sS http://127.0.0.1:8766/api/health
```
