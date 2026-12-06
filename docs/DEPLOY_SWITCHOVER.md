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

在 `/srv/pgj/v3/app/.env` 中写入生产按量计费模型配置（主线模型 `glm-5.3-flash`）：

```ini
PGJ_VLM_ENDPOINT=https://open.bigmodel.cn/api/paas/v4/chat/completions
PGJ_VLM_API_KEY=<智谱按量计费 Key>
PGJ_VLM_MODEL=glm-5.3-flash
PGJ_GLM_API_KEY=<智谱按量计费 Key>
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

重载启动并执行烟雾检查：

```bash
sudo systemctl daemon-reload
sudo systemctl start pgj-backend
sudo systemctl status pgj-backend --no-pager
/srv/pgj/v3/app/.venv/bin/python /srv/pgj/v3/app/scripts/smoke_check.py --base-url http://127.0.0.1:8766
curl -sS https://pgj.cycat.xyz/api/health
```

## 3. 日常 Git 同步更新步骤

本地测试通过并推送到 Gitee `main` 后，在服务器上执行：

```bash
sudo -u pgj git -C /srv/pgj/v3/app pull --ff-only origin main
# 仅当 pyproject.toml 依赖有变化时执行：
# sudo -u pgj /srv/pgj/v3/app/.venv/bin/pip install -e /srv/pgj/v3/app
sudo systemctl restart pgj-backend
sudo systemctl status pgj-backend --no-pager
/srv/pgj/v3/app/.venv/bin/python /srv/pgj/v3/app/scripts/smoke_check.py --base-url http://127.0.0.1:8766
```

## 4. 10 秒应急回滚预案

因旧版 `/srv/pgj/app` 与数据库全程只读未改动，如遇阻断问题可立即切回旧版：

```bash
sudo cp /srv/pgj/backups/before-question-tags-b4a0d78-20261203/pgj-backend.service.v2.bak /etc/systemd/system/pgj-backend.service
sudo systemctl daemon-reload
sudo systemctl restart pgj-backend
curl -sS http://127.0.0.1:8766/api/health
```
