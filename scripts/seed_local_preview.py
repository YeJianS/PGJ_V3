"""Seed a local isolated preview database (data/preview/) with 22 holdout runs, mock student names,
and V3 workbook-layout answer keys (including original stems, display_templates, and cropped figures)."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from pgj.answer_key import SCHEMA_VERSION
from pgj.drafter import materialize_question_figures
from pgj.storage import PGJStore

PREVIEW_DIR = Path("data/preview")
HOLDOUT_RUNS = Path("data/runs/phase1-holdout-v1")
HOLDOUT_PHOTOS = Path("data/holdout/photos")
ANSWER_KEYS = Path("data/benchmark/answer_keys")
OLD_V2 = Path("D:/Ai_projects/CAT_pgj_v2/data/v2")

# Known read-only blank template images for P45-P50 (for visual side-by-side & figure extraction)
BLANK_TEMPLATE_SHAS = {
    45: "4b407227892483643ff1c1dc5286260dead5d540b378f4a1d6858af2325529ed",
    46: "b6bce7d3e985bcec88d7244c6621c70ae9022d6b826e9b7a41fc37cdac799a0a",
    48: "5decf4bccc29e7ef2af328154d2d1cd9dbd68eb53626f29d5cb82b316030ddf1",
    49: "8e8985f92cd0c99db4f3e7f5caadf9788328c54d2ef011158f57d5b118c9ac82",
    50: "285f820d4dad7213ac1f6e713251cd9ee4eb9e6fe7e4c2313871005b05c9a6cd",
}

# Preview-only presentation metadata (simulates drafter-v2 output for the 5 benchmark pages)
PREVIEW_PRESENTATION: dict[int, dict[str, dict[str, Any]]] = {
    45: {
        "q1": {
            "title": "1. 把口诀补充完整。",
            "layout_cols": 3,
            "fields": {
                "q1-f1": ("三九( )", "三九（{{slot}}）"),
                "q1-f2": ("六九( )", "六九（{{slot}}）"),
                "q1-f3": ("五九( )", "五九（{{slot}}）"),
                "q1-f4": ("四九( )", "四九（{{slot}}）"),
                "q1-f5": ("九九( )", "九九（{{slot}}）"),
                "q1-f6": ("七九( )", "七九（{{slot}}）"),
                "q1-f7": ("二九( )", "二九（{{slot}}）"),
                "q1-f8": ("( )九七十二", "（{{slot}}）九七十二"),
                "q1-f9": ("( )九二十七", "（{{slot}}）九二十七"),
            },
        },
        "q2": {
            "title": "2. 算一算，填一填。",
            "layout_cols": 3,
            "fields": {
                "q2-f1": ("9×2=", "9×2={{slot}}"),
                "q2-f2": ("5×9=", "5×9={{slot}}"),
                "q2-f3": ("7×9=", "7×9={{slot}}"),
                "q2-f4": ("6×9=", "6×9={{slot}}"),
                "q2-f5": ("9×8=", "9×8={{slot}}"),
                "q2-f6": ("9×9=", "9×9={{slot}}"),
                "q2-f7": ("2×9+9=", "2×9+9={{slot}}"),
                "q2-f8": ("9×4-9=", "9×4-9={{slot}}"),
                "q2-f9": ("3×9+9=", "3×9+9={{slot}}"),
                "q2-f10": ("9×3=30-□", "9×3=30-{{slot}}"),
                "q2-f11": ("9×5=50-□", "9×5=50-{{slot}}"),
            },
        },
        "q3": {
            "title": "3. 看图填一填，算一算。",
            "stem": "一共有多少个小三角形？",
            "figure_box": [72, 462, 645, 595],
            "layout_cols": 2,
            "fields": {
                "q3-f1": ("一个大三角形由( )个小三角形拼成", "一个大三角形是由（{{slot}}）个小三角形拼成的。"),
                "q3-f2": ("算式第一个数", "算式：{{slot}}"),
                "q3-f3": ("算式运算符号", "符号：{{slot}}"),
                "q3-f4": ("算式第二个数", "第二个乘数：{{slot}}"),
                "q3-f5": ("算式得数（个）", "= {{slot}}（个）"),
            },
        },
        "q4": {
            "title": "*4. 分一分，填一填。",
            "figure_box": [72, 718, 922, 912],
            "layout_cols": 2,
            "fields": {
                "q4-f1": ("小长条代表( )", "小长条代表（{{slot}}）。"),
                "q4-f2": ("大长方形代表( )", "大长方形代表（{{slot}}）。"),
            },
        },
    },
    46: {
        "q1": {
            "title": "1. 算一算，填一填。",
            "layout_cols": 3,
            "fields": {
                "q1-f1": ("9×4=", "9×4={{slot}}"),
                "q1-f2": ("5×9=", "5×9={{slot}}"),
                "q1-f3": ("9×9=", "9×9={{slot}}"),
                "q1-f4": ("3×9=", "3×9={{slot}}"),
                "q1-f5": ("9×7=", "9×7={{slot}}"),
                "q1-f6": ("8×9=", "8×9={{slot}}"),
                "q1-f7": ("3×8+3=", "3×8+3={{slot}}"),
                "q1-f8": ("3×8+8=", "3×8+8={{slot}}"),
                "q1-f9": ("3×8-8=", "3×8-8={{slot}}"),
                "q1-f10": ("( )×9=54", "({{slot}})×9=54"),
                "q1-f11": ("2×( )=18", "2×({{slot}})=18"),
                "q1-f12": ("6×( )=24", "6×({{slot}})=24"),
                "q1-f13": ("( )×7=49", "({{slot}})×7=49"),
                "q1-f14": ("4×( )=32", "4×({{slot}})=32"),
                "q1-f15": ("3×( )=24", "3×({{slot}})=24"),
            },
        },
        "q2": {
            "title": "2. 在每两个 ○ 之间画两颗 ☆，共要画多少颗 ☆？",
            "figure_box": [125, 382, 355, 515],
            "fields": {
                "q2-f1": ("共要画多少颗☆", "", "在每两个 ○ 之间画两颗 ☆，共要画多少颗 ☆？"),
            },
        },
        "printed-main-3": {
            "title": "3. 蛋糕店的 3 名阿姨正在装蛋黄酥，有 A，B 两种盒子，A 种盒子每盒能装 6 个，B 种盒子每盒能装 9 个。",
            "fields": {
                "q3-1-f1": ("(1) 王阿姨用A种盒子装满9盒", "", "（1）王阿姨用 A 种盒子装满了 9 盒，共装了多少个？"),
                "q3-2-f1": ("(2) 李阿姨用A、B两种盒子各装满1盒", "", "（2）李阿姨用 A，B 两种盒子各装满了 1 盒，共装了多少个？"),
                "q3-3-f1": ("(3) 张阿姨用A种2盒、B种1盒", "", "（3）张阿姨用 A 种盒子装满了 2 盒，用 B 种盒子装满了 1 盒，共装了多少个？"),
            },
        },
    },
    48: {
        "source-review-48-1": {
            "title": "1. 算一算，填一填。",
            "layout_cols": 3,
            "fields": {
                "s48_1_1": ("9×5=", "9×5={{slot}}"),
                "s48_1_2": ("7×9=", "7×9={{slot}}"),
                "s48_1_3": ("9×8=", "9×8={{slot}}"),
                "s48_1_4": ("45÷5=", "45÷5={{slot}}"),
                "s48_1_5": ("63÷9=", "63÷9={{slot}}"),
                "s48_1_6": ("72÷9=", "72÷9={{slot}}"),
                "s48_1_7": ("45÷9=", "45÷9={{slot}}"),
                "s48_1_8": ("63÷7=", "63÷7={{slot}}"),
                "s48_1_9": ("72÷8=", "72÷8={{slot}}"),
                "s48_1_10": ("( )×6=54", "({{slot}})×6=54"),
                "s48_1_11": ("81÷( )=9", "81÷({{slot}})=9"),
                "s48_1_12": ("( )÷9=2", "({{slot}})÷9=2"),
                "s48_1_13": ("( )×7=14", "({{slot}})×7=14"),
                "s48_1_14": ("27÷( )=3", "27÷({{slot}})=3"),
                "s48_1_15": ("( )÷1=9", "({{slot}})÷1=9"),
            },
        },
        "source-review-48-2": {
            "title": "2. 括号里最大能填几？",
            "layout_cols": 3,
            "fields": {
                "s48_2_1": ("( )×9<70", "({{slot}})×9<70"),
                "s48_2_2": ("7×( )<65", "7×({{slot}})<65"),
                "s48_2_3": ("4×( )<40", "4×({{slot}})<40"),
                "s48_2_4": ("( )×3<28", "({{slot}})×3<28"),
                "s48_2_5": ("8×( )<75", "8×({{slot}})<75"),
                "s48_2_6": ("9×( )<50", "9×({{slot}})<50"),
            },
        },
        "source-review-48-3": {
            "title": "3. 填一填。",
            "stem": "左列为 24 ÷ □ = □（共 4 行），右列为 18 ÷ □ = □（共 4 行），每行算式答案不唯一且不能重复。",
            "layout_cols": 2,
            "fields": {},
        },
        "source-review-48-4": {
            "title": "4. 二（1）班 45 个小朋友排队做操，每 9 人排成一行，一共排了几行？",
            "figure_box": [515, 718, 965, 882],
            "fields": {
                "s48_4_1": ("一共排了几行", "", "二（1）班 45 个小朋友排队做操，每 9 人排成一行，一共排了几行？"),
            },
        },
    },
    49: {
        "q1": {
            "title": "1. 一盒糖果有 9 颗，4 盒糖果有多少颗？把这些糖果平均分给 6 名同学，每名同学分到几颗？",
            "fields": {
                "q1_f1": ("糖果两问应用题", "", "一盒糖果有 9 颗，4 盒糖果有多少颗？把这些糖果平均分给 6 名同学，每名同学分到几颗？"),
            },
        },
        "q2": {
            "title": "2. 看图解决问题。",
            "figure_box": [120, 275, 845, 352],
            "fields": {
                "q2a_f1": ("(1) 买4个枕头面包带了多少钱", "", "（1）明明带的钱正好可以买 4 个枕头面包，他带了多少钱？"),
                "q2b_f1": ("(2) 全部买三明治可以买几个", "", "（2）如果明明带的钱全部买三明治，可以买几个？"),
            },
        },
        "q3": {
            "title": "3. 王阿姨带的钱正好可以买 2 支熊猫棒冰。要把这些钱都用完，王阿姨还可以选择买哪种棒冰？可以买几支？",
            "figure_box": [125, 695, 735, 795],
            "fields": {
                "q3_f1": ("还可以选择买哪种棒冰、买几支", "", "要把这些钱都用完，王阿姨还可以选择买哪种棒冰？可以买几支？"),
            },
        },
    },
    50: {
        "q1": {
            "title": "1. 算一算，填一填。",
            "layout_cols": 3,
            "fields": {
                "q1_f1": ("42÷7=", "42÷7={{slot}}"),
                "q1_f2": ("64÷8=", "64÷8={{slot}}"),
                "q1_f3": ("63÷9=", "63÷9={{slot}}"),
                "q1_f4": ("35÷5=", "35÷5={{slot}}"),
                "q1_f5": ("32÷4=", "32÷4={{slot}}"),
                "q1_f6": ("54÷6=", "54÷6={{slot}}"),
                "q1_f7": ("28÷( )=7", "28÷({{slot}})=7"),
                "q1_f8": ("56÷( )=8", "56÷({{slot}})=8"),
                "q1_f9": ("( )÷9=8", "({{slot}})÷9=8"),
            },
        },
        "q2": {
            "title": "2. 面包店搞促销活动，原价每个 10 元，现在买 3 个只要 27 元。现在每个面包多少钱？每个比原来便宜多少钱？",
            "fields": {
                "q2_f1": ("现在每个多少钱、便宜多少钱", "", "现在每个面包多少钱？每个比原来便宜多少钱？"),
            },
        },
        "printed-main-3": {
            "title": "3. 游乐园票价问题。",
            "figure_box": [150, 430, 972, 628],
            "layout_cols": 2,
            "fields": {
                "q3_f1": ("票价表：小火车每人每次( )元", "小火车：每人每次（{{slot}}）元"),
                "q3_f2": ("票价表：海盗船每人每次( )元", "海盗船：每人每次（{{slot}}）元"),
                "q3_1_f1": ("(1) 小火车与海盗船票价各是多少元", "", "（1）6 个小朋友玩 1 次小火车要 48 元，小火车的票价是多少元？海盗船的票价比小火车便宜 2 元，海盗船的票价是多少元？"),
                "q3_2_f1": ("(2) 小丽玩了什么项目、玩了几次", "", "（2）小明和小丽花了同样多的钱玩了不同的项目，已知小明玩了 2 次碰碰车，小丽玩了什么项目？玩了几次？"),
            },
        },
    },
}

# Synthetic preview roster names (for UI preview only; never real student names)
MOCK_STUDENTS = [
    ("01", "王子轩"), ("02", "李雨桐"), ("03", "张浩宇"), ("04", "刘欣怡"),
    ("05", "陈思远"), ("06", "杨梓涵"), ("07", "黄明轩"), ("08", "赵诗涵"),
    ("09", "周俊熙"), ("10", "吴语嫣"), ("11", "徐子墨"), ("12", "孙梦琪"),
    ("13", "胡宇航"), ("14", "朱若溪"), ("15", "高一诺"), ("16", "林泽宇"),
    ("17", "何婉清"), ("18", "郭嘉豪"), ("19", "马可馨"), ("20", "罗子涵"),
    ("21", "梁书瑶"), ("22", "宋承泽"),
]

_INTERNAL_ID_RE = re.compile(r"\b[sq]\d+[_-]\d+(?:[_-]\d+)?\b", flags=re.IGNORECASE)


def _clean_teacher_text(text: str) -> str:
    """Remove internal field IDs like s48_3_5 from human-facing prompt/basis."""
    t = _INTERNAL_ID_RE.sub("", text)
    t = t.replace("本行的除数与商", "除数与商").replace("的除数与商", "除数与商")
    return re.sub(r"\s+", " ", t).strip()


def _friendly_prompt_label(rule: dict[str, Any]) -> str:
    basis = _clean_teacher_text(str(rule.get("basis", "")))
    if "乘积须等于已印刷的总数" in basis:
        m = re.search(r"总数(\d+)", basis)
        total = m.group(1) if m else "总数"
        return f"{total} ÷ □ = □（答案不唯一）"
    return basis[:36]


def main() -> None:
    if PREVIEW_DIR.exists():
        for child in PREVIEW_DIR.iterdir():
            if child.name == "highlights":
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    store = PGJStore(PREVIEW_DIR)

    store.create_teacher(
        teacher_id="preview-teacher",
        username="teacher",
        display_name="预览教师",
        password="preview123",
        is_admin=True,
    )
    store.create_class(class_id="class-205", teacher_id="preview-teacher", name="205班")
    for seat_no, name in MOCK_STUDENTS:
        store.add_student(student_id=f"stu-{seat_no}", class_id="class-205", seat_no=seat_no, name=name)

    # Seed 5 approved answer keys with workbook-layout presentation & extracted figures
    for page in (45, 46, 48, 49, 50):
        raw = json.loads((ANSWER_KEYS / f"P{page}.json").read_text(encoding="utf-8"))
        v3_rules = []
        for r in raw["rules"]:
            rc = dict(r)
            rc["basis"] = _clean_teacher_text(str(rc.get("basis", "")))
            kind = rc.get("kind", "integer")
            basis = rc["basis"]
            if not rc.get("knowledge_ids"):
                if kind == "choice" or "口诀" in basis:
                    rc["knowledge_ids"] = ["KP-U05-01"]
                    rc["competency_ids"] = ["COMP-04"]
                elif kind == "open_question" and rc.get("requires_solution", True):
                    rc["knowledge_ids"] = ["KP-U05-04"]
                    rc["competency_ids"] = ["COMP-09", "COMP-10"]
                    rc.setdefault("ordered_factors", True)
                elif kind == "open_question":
                    rc["knowledge_ids"] = ["KP-U05-03"]
                    rc["competency_ids"] = ["COMP-04", "COMP-07"]
                else:
                    rc["knowledge_ids"] = ["KP-U05-02"]
                    rc["competency_ids"] = ["COMP-04"]
            v3_rules.append(rc)

        pres_page = PREVIEW_PRESENTATION.get(page, {})
        v3_questions = []
        rule_by_fid = {fid: r for r in v3_rules for fid in r["field_ids"]}
        for q_idx, q in enumerate(raw["questions"], start=1):
            qid = q["question_id"]
            pq = pres_page.get(qid, {})
            pf_map = pq.get("fields", {})
            v3_fields = []
            for f in q["fields"]:
                fid = f["field_id"]
                r = rule_by_fid.get(fid, {})
                pf = pf_map.get(fid)
                if pf:
                    plabel = pf[0]
                    dtpl = pf[1] if len(pf) > 1 else ""
                    qtext = pf[2] if len(pf) > 2 else ""
                else:
                    plabel = _friendly_prompt_label(r)
                    dtpl = ""
                    qtext = ""
                field_obj: dict[str, Any] = {
                    "field_id": fid,
                    "prompt_label": plabel,
                    "slot_kind": r.get("kind", "integer"),
                }
                if dtpl:
                    field_obj["display_template"] = dtpl
                if qtext:
                    field_obj["question_text"] = qtext
                v3_fields.append(field_obj)

            q_obj: dict[str, Any] = {
                "question_id": qid,
                "title": pq.get("title") or f"{q_idx}. 作业题",
                "fields": v3_fields,
            }
            if pq.get("stem"):
                q_obj["stem"] = pq["stem"]
            if pq.get("layout_cols"):
                q_obj["layout_cols"] = pq["layout_cols"]
            if pq.get("figure_box"):
                q_obj["figure_box"] = list(pq["figure_box"])
            v3_questions.append(q_obj)

        blank_sha = BLANK_TEMPLATE_SHAS.get(page)
        stored_blank_sha = None
        saved_blank_path: Path | None = None
        if blank_sha:
            found = next((p for p in OLD_V2.rglob(blank_sha) if p.is_file()), None)
            if found:
                stored_blank_sha, saved_blank_path = store.store_photo_bytes(found.read_bytes())

        ak = {
            "schema": SCHEMA_VERSION,
            "workbook_id": "WB-G2A-2025",
            "page": page,
            "status": "teacher_approved",
            "blank_photo_sha256": stored_blank_sha,
            "questions": v3_questions,
            "rules": v3_rules,
        }
        if saved_blank_path is not None:
            materialize_question_figures(saved_blank_path, ak, store)
        store.save_answer_key(ak, approved_by="teacher")

    # Seed 22 holdout submissions mapped to mock students 01..22
    count = 0
    for idx, run_file in enumerate(sorted(HOLDOUT_RUNS.glob("HO-*.json"))):
        run = json.loads(run_file.read_text(encoding="utf-8"))
        sha = run["frozen_inputs"]["photo_sha256"]
        src_photo = HOLDOUT_PHOTOS / f"{sha}.jpg"
        if src_photo.is_file():
            store.store_photo_bytes(src_photo.read_bytes())
        seat_no = MOCK_STUDENTS[idx % len(MOCK_STUDENTS)][0]
        store.save_submission(
            submission_id=run["submission_id"],
            teacher_id="preview-teacher",
            class_id="class-205",
            student_id=f"stu-{seat_no}",
            run=run,
        )
        count += 1

    print(f"Seeded local preview in {PREVIEW_DIR}: {count} submissions (students 01..22), 5 answer keys with figures.")
    print("Login credentials for local preview only: username=teacher, password=preview123")


if __name__ == "__main__":
    main()
