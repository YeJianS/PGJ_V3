"""离线比较两组已保存的客观题读数。输入为已筛选的逐格 JSON 数组，见 scripts/README.md。

仅统计已记录的判定与两次一致的子集，不调用模型、不读图、不修改成绩。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DECIDED = {"correct", "incorrect"}


def same_text(left: dict, right: dict) -> bool:
    """比较已写的内容。保留前导零、符号和位数，不按数值比较。"""
    if left["status"] != "written" or right["status"] != "written":
        return False
    a, b = left["literal"].strip(), right["literal"].strip()
    return bool(a) and a == b


def agreed(a: dict, b: dict) -> bool:
    return same_text(a, b) and a["verdict"] == b["verdict"] and a["verdict"] in DECIDED


def summarize(pairs: list[tuple[dict, dict | None]]) -> dict[str, int]:
    """输入只含有明确参照的已作答格，None 表示两次不能共同确认。"""
    judged = [(ref, rec) for ref, rec in pairs if rec and rec["verdict"] in DECIDED]
    return {
        "written": len(pairs),
        "exact": sum(bool(rec) and same_text(ref, rec) for ref, rec in pairs),
        "decided": len(judged),
        "right_verdict": sum(ref["verdict"] == rec["verdict"] for ref, rec in judged),
        "false_alarm": sum(ref["verdict"] == "correct" and rec["verdict"] == "incorrect"
                           for ref, rec in judged),
        "miss": sum(ref["verdict"] == "incorrect" and rec["verdict"] == "correct"
                    for ref, rec in judged),
        "true_errors": sum(ref["verdict"] == "incorrect" for ref, _ in pairs),
        "true_errors_pending": sum(ref["verdict"] == "incorrect" and
                                   (rec is None or rec["verdict"] == "uncertain")
                                   for ref, rec in pairs),
        "written_read_blank": sum(rec is not None and rec["status"] == "blank" for _, rec in pairs),
    }


def compare(rows: list[dict], first: str, second: str) -> dict:
    """在同一批必填格上比较。缺少任一组记录时报错，避免把缺失结果从分母中删掉。"""
    if first == second or not rows:
        raise ValueError("需要两个不同的读图方案和非空的逐格记录")
    seen = set()
    a_rows, b_rows, common = [], [], []
    blanks = unclear = blank_a = blank_b = blank_both = fixed = broken = 0
    for row in rows:
        key = (row["case"], row["field_id"])
        if key in seen:
            raise ValueError("同一份作业有重复的空号")
        seen.add(key)
        ref = row["reference"]
        a, b = row["runs"][first], row["runs"][second]
        for rec in (a, b):
            if (rec["status"] not in {"written", "blank", "unclear"}
                    or rec["verdict"] not in DECIDED | {"uncertain"}):
                raise ValueError("读数状态或判定无效")
        if ref["status"] == "blank":
            blanks += 1
            blank_a += a["verdict"] in DECIDED
            blank_b += b["verdict"] in DECIDED
            blank_both += agreed(a, b)
            continue
        if ref["status"] == "unclear":
            unclear += 1
            continue
        if ref["status"] != "written" or ref["verdict"] not in DECIDED or not ref["literal"].strip():
            raise ValueError("可辨的必填格需要原文和明确判定")
        a_rows.append((ref, a))
        b_rows.append((ref, b))
        common.append((ref, a if agreed(a, b) else None))
        fixed += not same_text(ref, a) and same_text(ref, b)
        broken += same_text(ref, a) and not same_text(ref, b)
    return {
        "cells": len(seen),
        "unclear_reference": unclear,
        "required_blanks": blanks,
        "first_blank_decided": blank_a,
        "second_blank_decided": blank_b,
        "agreed_blank_decided": blank_both,
        "first": summarize(a_rows),
        "second": summarize(b_rows),
        "agreed_only": summarize(common),
        "text_recovered": fixed,
        "text_lost": broken,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("first")
    parser.add_argument("second")
    args = parser.parse_args()
    result = compare(json.loads(args.matrix.read_bytes()), args.first, args.second)
    print(json.dumps(result, ensure_ascii=False, indent=2))
