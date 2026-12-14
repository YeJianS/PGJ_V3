# PGJ V3

课堂作业本采集批改系统（V3）。目标：首批判定率高、切实减轻教师负担、积累可指导教学的数据。

- 计划与状态：[docs/PLAN.md](docs/PLAN.md)
- 旧项目资源迁移：[docs/MIGRATION.md](docs/MIGRATION.md)
- 协作规则：[AGENTS.md](AGENTS.md)

## 环境

```powershell
uv sync
Copy-Item .env.example .env   # 然后手工填入密钥
uv run python -m unittest discover -s tests -v
```

私有数据放在 `data/`（不进 Git），复制来源登记在 `data/MANIFEST.md`。

## 采集机

在采集机上用 `uv sync --extra capture` 安装依赖。设备配置和缓存放在 `data/collector/`。启动、核对和回退步骤见[采集端操作说明](docs/COLLECTOR.md)，终端限制见 [Windows 锁定验收草案](docs/采集端Windows锁定方案与验收.md)。

## 许可证

本项目采用 [MIT License](LICENSE) 开源。
