# scripts

一次性或运维脚本放这里；每个脚本开头注明用途和输入。

## 已有客观题读数的离线比较

`compare_objective_reads.py` 只输出汇总，不请求模型。先按题意筛出必填的客观题，排除连线、作图、开放题和应留空的选项。两组需使用同一原图、空号和评分规则。把数据放在被忽略的 `data/`，每行记录由作业代号、空号、参照和两组或多组读数组成。以下为合成示例。

```json
[
  {
    "case": "demo",
    "field_id": "a",
    "reference": {"status": "written", "literal": "07", "verdict": "incorrect"},
    "runs": {
      "page": {"status": "written", "literal": "07", "verdict": "incorrect"},
      "row": {"status": "written", "literal": "7", "verdict": "correct"}
    }
  }
]
```

```powershell
uv run python scripts/compare_objective_reads.py data/matrix.json page row
```

参照中的 `blank` 和 `unclear` 单列。参照为 `written` 的格必须有明确对错。判定率用 `decided / written`，判定正确率用 `right_verdict / decided`，完整转写率用 `exact / written`。原文仅去掉两端空白。两组缺失的空号不能静默丢掉，模型漏读应记为 `unclear` 和 `uncertain`。两组都已写、同文、同判且结论明确的格才计入 `agreed_only` 的已判数，分歧保留在分母中。两次相同也可能一起读错。

单独检查 `agreed_blank_decided`。两次读图给必填空白补了同一答案且作出同一明确判定，也会被这个指标记录。

## 固定开发集离线回放

`replay_objective_benchmark.py` 从 `data/benchmark/development-reviewed-02.json` 读取案例清单，按案例代号查找同名 JSON。输入可为客观题试批记录本身，或含 `run` 的包装对象。需要本机私有基准、对应答案表和 `capture` 依赖。在仓库根目录运行。

```powershell
uv run --extra capture python scripts/replay_objective_benchmark.py data/glm-1215/selected --output data/benchmark-diff.json
```

按原图和答案表摘要核对输入，用已保存的读数重新判定，不调用模型、不写回原记录。旧记录缺少所需的插图复读时，该格保留待核。终端仅显示汇总，逐格差异可选写入 `data/` 下的新文件。清单中本次范围内的回归项和已定位的手写数字、空白误读任一未通过时返回非零退出码。范围外字段单列，不参与此处的指标。

