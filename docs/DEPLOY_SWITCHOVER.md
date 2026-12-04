# PGJ V3 服务器替换上线与回滚清单

适用前提：用户确认替换窗口后执行。**绝不修改旧服务器 `/srv/cat`、`cat@` 服务、Caddy 端口配置，也绝不修改旧业务数据 `/srv/pgj/app/data`。**

## 1. 目录与隔离原则

| 项目 | 位置 | 说明 |
| --- | --- | --- |
| 旧版程序与数据（只读保留） | `/srv/pgj/app`、`/srv/pgj/app/data` | 仅用于只读迁移账号/班级/名单/设备口令，作为 10 秒回滚基线 |
| V3 程序目录 | `/srv/pgj/v3/app` | 独立运行目录与 `.venv` |
| V3 数据目录 | `/srv/pgj/v3/data` | 独立 SQLite、照片、配图与回放记录 |
| 反代与端口 | `https://pgj.cycat.xyz` → `127.0.0.1:8766` | 沿用现有 `/etc/caddy/pgj.caddy`，不对外暴露 8766 |
| systemd 服务 | `/etc/systemd/system/pgj-backend.service` | 备份旧文件后再切换，支持一键回滚 |

## 2. 上线前核查（切换前完成）

1. 本地 `uv run python -m unittest discover -s tests -v` 全部通过，工作区干净并已推送至远端 `pgj_v3`。
2. 确认教室采集机（N150）处于空闲状态，无正在上传的作业队列。
3. 准备好按量计费的 DashScope API Key（不把个人 Token Plan 用于自动批量后端）。

## 3. 切换步骤（需用户授权后在服务器执行）

### 3.1 准备 V3 程序与依赖（不影响正在运行的旧服务）

```bash
sudo -u pgj mkdir -p /srv/pgj/v3/app /srv/pgj/v3/data
# 传输或克隆已发布提交到 /srv/pgj/v3/app
cd /srv/pgj/v3/app
sudo -u pgj uv sync --frozen
```

在 `/srv/pgj/v3/app/.env` 写入生产按量计费密钥（权限 `600`，属主 `pgj`）：

```bash
DASHSCOPE_API_KEY=<按量计费密钥>
PGJ_VLM_MODEL=qwen3-vl-plus
```

### 3.2 只读导入旧库基础数据（教师账号、班级、名单、N150 设备口令哈希）

```bash
cd /srv/pgj/v3/app
sudo -u pgj .venv/bin/python scripts/import_legacy_data.py \
  --legacy-db /srv/pgj/app/data/<旧库文件名>.sqlite3 \
  --data-dir /srv/pgj/v3/data
```

说明：脚本以 SQLite `mode=ro` 只读打开旧库，保留原密码哈希与设备 `token_hash`，教师与教室 N150 采集机无需重设密码或重新配对。

### 3.3 备份并切换 `pgj-backend.service`

```bash
sudo cp /etc/systemd/system/pgj-backend.service /srv/pgj/backups/pgj-backend.service.v2.bak
```

将 `/etc/systemd/system/pgj-backend.service` 中的工作目录与启动命令切换为：

```ini
WorkingDirectory=/srv/pgj/v3/app
EnvironmentFile=/srv/pgj/v3/app/.env
ExecStart=/srv/pgj/v3/app/.venv/bin/python -m pgj --host 127.0.0.1 --port 8766 --data-dir /srv/pgj/v3/data --proxy-headers
```

重载并重启服务：

```bash
sudo systemctl daemon-reload
sudo systemctl restart pgj-backend
sudo systemctl status pgj-backend --no-pager
```

### 3.4 切换后烟雾验收

```bash
cd /srv/pgj/v3/app
.venv/bin/python scripts/smoke_check.py --base-url http://127.0.0.1:8766
```

预期全部 `[OK]`：`health -> 200`、`roster -> 401`、`classes -> 401`。随后执行：
1. 浏览器打开 `https://pgj.cycat.xyz`，用原教师账号登录，核对班级与名单；
2. 教室 N150 实拍 1 张测试页，确认上传成功并进入异步队列；
3. 上传空白作业本页起草并发布答案表，确认自动批改、小题特写审核与大屏统计闭环通过；
4. 实采补齐 8 张封存验收样本（凑满 ≥30 张）并补记阶段 1 完整封存验收报告。

## 4. 10 秒快速回滚预案

如切换后发现任何阻断问题，立即恢复旧服务（旧数据全程未被改动）：

```bash
sudo cp /srv/pgj/backups/pgj-backend.service.v2.bak /etc/systemd/system/pgj-backend.service
sudo systemctl daemon-reload
sudo systemctl restart pgj-backend
curl -s -o /dev/null -w 'health:%{http_code}\n' http://127.0.0.1:8766/api/health
```
