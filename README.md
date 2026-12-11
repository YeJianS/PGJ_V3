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

## 许可证

本项目采用 [MIT License](LICENSE) 开源。
