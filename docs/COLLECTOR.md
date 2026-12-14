# 教室采集端操作说明

## 日常采集

- 每次只放一个班的作业。两班都在左页蓝色学号旁的空白处清楚写三位班号，例如 `206班 07号`。印章清楚时只补班号即可。下次仍打开同一跨页时沿用已有标记。避免在背面蓝章透印的位置写号。
- 右页垫一张不透字的白纸挡住背面印迹，避开装订线和题面。整本四边留黑边，纸张别贴画面边缘。每班先试两本，看两页是否同人。班末按实收本数核对成功数、未提交原图和名单中的重复或缺号，再换班。
- 设备同时允许多班，只有学号时目前默认 205。看板切换只改显示。若要改为缺班号一律待核，在教师端管理采集设备时清空无班号默认班，并确认两班都标了班号。更改前先核对设备配对班和名单。
- 本地待处理原图在教师维护页查看。已有原图时先核对，避免重复补拍。服务器的待处理照片列表无法反映本地尚未分页的照片。

## 安装与启动

仓库使用 Gitee 的 `pgj_v3/main`。采集端、数据端各自启动，互不部署。采集机工作区为 `C:/projects/PGJ_V3`。保留 ET28 Plus 运行时、采集账户交互会话、8768 端口和独立的本地数据目录。

1. 在项目根目录执行 `uv sync --extra capture`。使用已有 Python 虚拟环境时也可执行 `scripts/install_collector_dependencies.ps1`。仅运行采集所需的包，无需生产批改密钥。
2. 将已有配对文件放到 `data/collector/classroom.json`。沿用设备证书、维护凭证、空台标定、分页模式、语音、采集库、原图和上传缓存。复制数据库时先停采并用 SQLite 备份接口，不复制运行中的日志代替数据库。其他设备不得复用本机凭证。
3. 用采集账号运行 `./scripts/start_collector.ps1`，打开 [学生页](http://127.0.0.1:8768/)。[健康接口](http://127.0.0.1:8768/api/health) 显示启动时版本。相机连接、标定、上传队列与班级看板另查本地状态页。需要新装登录任务时，管理员运行 `scripts/install_collector_autostart.ps1`。Windows 展台功能见[验收草案](采集端Windows锁定方案与验收.md)。

## 现有教室设备的启动方式

现有设备优先使用原登录任务。它在 collect 的交互会话中运行，登录触发延迟 20 秒。手动启动可用下列命令，无需改变系统脚本策略。

```powershell
schtasks.exe /Run /TN CAT-Collector-Autostart
```

计划任务仍调用 `C:/projects/cat-pgj/scripts/start_collector.ps1`。在该脚本的参数行之后已加入下列转发逻辑。旧目录和 `use-v3` 标志都是当前启动链的一部分。旧仓库禁止直接拉取覆盖此入口。以后可由管理员用 V3 的安装脚本把原任务直接指向新目录，验证后再解除这项依赖。

```powershell
$v3Root = 'C:\projects\PGJ_V3'
if (Test-Path -LiteralPath "$v3Root\data\collector\use-v3") {
    & "$v3Root\scripts\start_collector.ps1" -Port $Port
    exit $LASTEXITCODE
}
```

原脚本、原桌面说明和任务 XML 分别备份在 V3 `data/collector/` 下的 `start_collector.original.ps1`、`desktop-before.md` 和 `autostart-before.xml`。紧急回退前按下一节保护新数据，停采并确认 8768 已释放，把标志文件改名为 `use-v3.disabled` 后运行原任务。恢复 V3 时将标志改回。不得同时使用两个数据库接续采集。

## 更新和回退

- 在工作站核对修改并测试，经许可推送。采集机执行 `git status -sb` 核对本地差异，确认没有正在拍摄、待分页或待上传的作业。停采并退出本机服务后执行 `git pull --ff-only origin main`，依赖有变化时同步环境，再运行启动脚本。比对两机 `git rev-parse HEAD` 与远端 `git ls-remote origin refs/heads/main`。启动脚本发现已有服务时直接返回，不能据此认定完成重启。
- 首次切换保留旧目录和原登录任务配置。回退时先停新端，检查切换后有无新采集，保全未传作业及新库，再用原目录和原启动配置启动。两套服务不可同时占用相机。数据端独立升级，见[部署手册](DEPLOY_SWITCHOVER.md)。
