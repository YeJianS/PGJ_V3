# Gitee 与 GitHub 双向镜像

[Gitee](https://gitee.com/ye-jiansheng-cy/pgj_v3) 和 [GitHub](https://github.com/YeJianS/PGJ_V3) 均公开。镜像由 Gitee 在云端执行，可从不同电脑或网页提交。本机默认远端仍为 Gitee。启用与验证状态见 [PLAN 第 9 节](PLAN.md#9-当前状态)。

## 配置

在 [Gitee 仓库镜像管理](https://gitee.com/ye-jiansheng-cy/pgj_v3/mirrors) 绑定 GitHub 账号，核对两端的分支、标签和提交一致后，给同一个仓库 `YeJianS/PGJ_V3` 分别添加两条镜像。

| 方向 | 触发方式 | 配置 |
| --- | --- | --- |
| Push | 推送到 Gitee 后，Gitee 向 GitHub 推送 | 镜像方向选 Push |
| Pull | 推送到 GitHub 后，GitHub 通过 Webhook 通知 Gitee 拉取 | 镜像方向选 Pull，勾选「自动从 GitHub 同步仓库」 |

按 [Gitee 官方说明](https://help.gitee.com/repository/settings/sync-between-gitee-github) 为镜像单独申请 GitHub 个人访问令牌并设置有效期。Push 和 Pull 需要 `repo`，自动创建 Webhook 还需要 `admin:repo_hook`。仅在 Gitee 镜像表单中填写。不要提交令牌或含凭据的 Webhook 地址。令牌到期前更新两条配置。

## 日常使用

**每次只向一端推送。** 镜像可能覆盖目标端的分支、标签和提交记录，无法保证在分叉时停止。Gitee 文档给出的单条镜像最短触发间隔为 5 分钟，建议跨平台提交相隔超过 30 分钟。切换平台或电脑前，先核对最新提交已经同步。

```powershell
git ls-remote https://gitee.com/ye-jiansheng-cy/pgj_v3.git refs/heads/main
git ls-remote https://github.com/YeJianS/PGJ_V3.git refs/heads/main
```

两行提交号相同后，在干净的本地 `main` 上执行 `git pull --ff-only`。按项目规定取得同意后，正常 `git push` 即可。无需更改默认远端或添加多个推送地址。镜像会同步远端其他分支和标签，推送前请检查提交历史中没有私有数据和密钥。Git LFS 对象不在镜像范围内。

## 未同步时

1. 暂停向两端提交，先看 Gitee 镜像管理页中对应方向的状态及报错。若 GitHub 的更新没有到达 Gitee，确认 Pull 已勾选自动同步，并检查 [GitHub Webhooks](https://github.com/YeJianS/PGJ_V3/settings/hooks) 中最近的 Push 投递结果。
2. 若两个远端均有新提交，先分别保留两端历史。不要直接点「更新」或强推。在本地比较、合并并验证，确认合并结果包含两端提交后再按项目规则推送。
3. 若只有一端领先，先排除凭据过期、权限不足和网络错误。确认源端包含目标端的全部分支、标签和提交后，才可在正确方向手动更新。连续失败 5 次会停止镜像，按管理页提示恢复。
