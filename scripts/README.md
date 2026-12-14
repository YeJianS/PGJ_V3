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

