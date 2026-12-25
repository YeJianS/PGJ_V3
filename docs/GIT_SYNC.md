# Gitee 与 GitHub 双向同步

[Gitee](https://gitee.com/ye-jiansheng-cy/pgj_v3) 和 [GitHub](https://github.com/YeJianS/PGJ_V3) 都是公开仓库。两端只同步 `main` 的 Git 提交和文件。其他分支、标签、Issue、PR、发行附件和本地未提交文件均不在范围内。同步不会部署应用，也不会修改工作目录。

## 日常使用

- 在 GitHub 更新 `main` 会触发 [Sync main with Gitee](https://github.com/YeJianS/PGJ_V3/actions/workflows/sync-main.yml)。
- 在 Gitee 更新 `main` 后，由同一工作流每 5 分钟检查一次。GitHub 可能排队或跳过某一轮。要立即检查，可在上述页面点 **Run workflow**，选择 `main`。
- 切换平台前，确认两边 `main` 的最新提交号相同。先在同一端完成一轮修改，可降低分叉概率。

本工作区的 `origin` 指向 Gitee，`github` 指向 GitHub。重新克隆时以实际远端为准。开始工作前，先比较两个远端的提交号。

```powershell
git ls-remote origin refs/heads/main
git ls-remote github refs/heads/main
```

两行提交号相同后，在干净的本地 `main` 上执行 `git pull --ff-only origin main`。提交后按项目规则确认推送授权，只向一端推送即可。请勿再叠加 Gitee 强制镜像或 Git 多地址推送。

## 同步停止时

1. **两边各有新提交**。工作流会报错并保留两条历史。先运行下面的命令核对两端差异。在本地合并两个分支并解决冲突，使合并提交包含双方历史。验证并获准后只向一端正常推送，等待工作流快进另一端。不要强推。

   ```powershell
   git fetch --no-tags origin main
   git fetch --no-tags github main
   git log --oneline --left-right origin/main...github/main
   ```

2. **工作流或私有路径变动**。只从 GitHub 更新 `.github/workflows/`。从 Gitee 引入工作流变动会停止。一旦新增历史含 `data/`、`runs/`、`.env`、本地配置或数据库等受保护路径，工作流也会停止。即使随后删除文件，原提交仍可能公开。请及时处置源仓库中的泄露并撤销受影响的凭据。路径检查不能识别所有敏感内容，推送前仍要审查暂存区。
3. **权限或读取失败**。两端均须公开且已有 `main`。向 Gitee 写入使用 [GitHub 仓库 Actions Secret](https://github.com/YeJianS/PGJ_V3/settings/secrets/actions) `GITEE_TOKEN`，只授予所需的 Git 读写权限。令牌到期时替换同名 Secret，再手动运行一次。向 GitHub 写入使用任务临时令牌。
4. **定时检查停用**。公开仓库连续 60 天没有仓库活动时，GitHub 会自动停用定时工作流。到 Actions 中重新启用并手动运行一次。详见 [GitHub 调度说明](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)。

如需暂停，在该工作流页面右上角菜单选择 **Disable workflow**。恢复前先核对两端提交号。
