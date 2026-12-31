"""Optional offline browser check: uv run --with playwright python tests/answer_groups_browser.py"""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
from playwright.sync_api import expect, sync_playwright

from pgj.web import create_app
from test_answer_groups import key, row


def local_editor(directory, items):
    def no_model():
        raise AssertionError("No model calls allowed")

    app = create_app(data_dir=Path(directory), enable_worker=False, vlm_client_factory=no_model)
    store = app.state.store
    store.create_teacher(teacher_id="example", username="teacher", display_name="演示", password="fixture")
    store.create_class(class_id="class", teacher_id="example", name="演示班")
    for ak in items:
        store.save_answer_key({**ak, "workbook_id": "WB-G2A-2025"})
    return app


def login(page, client):
    """Route every browser request into the disposable TestClient without a network listener."""
    origin = "http://pgj.test"

    def handle(route):
        req = route.request
        assert req.url.startswith(origin + "/")
        response = client.request(req.method, req.url[len(origin):], content=req.post_data_buffer,
                                  headers={"Content-Type": req.headers.get("content-type", "")})
        route.fulfill(status=response.status_code, body=response.content, content_type=response.headers.get("content-type"))

    page.route("**/*", handle)
    page.set_default_timeout(5000)
    page.goto(origin)
    page.fill("#u", "teacher")
    page.fill("#p", "fixture")
    page.click("#login-btn")
    page.click('[data-tab="answer-keys"]')
    expect(page.locator("#wb-sheet .wb-question").first).to_be_visible()


def exercise(page, store, original, ids):
    def save():
        with page.expect_response(lambda r: r.request.method == "PUT") as result:
            page.click("#ak-save-draft")
        assert result.value.status == 200
        saved = store.get_answer_key("WB-G2A-2025", 9)
        assert saved["status"] == "draft"
        page.evaluate("openAk(9)")
        return saved

    badges = page.locator(".wb-joint-badge")
    expect(badges).to_have_count(1)
    expect(page.locator(".wb-open .wb-slot")).to_have_text("□○□=□(袋)")
    assert "answer_groups" not in save()
    page.get_by_text("拆为独立解答位", exact=True).click()
    assert save()["answer_groups"] == []
    expect(badges).to_have_count(0)
    # Re-link in reverse order. Order on paper and original judgement rules survive.
    for fid in reversed(ids):
        page.locator(f'.wb-link-cb[data-fid="{fid}"]').click()
    page.get_by_text("合为一个解答位", exact=True).click()
    saved = save()
    assert saved["answer_groups"] == [ids]
    assert saved["rules"] == original["rules"]
    expect(page.locator(".wb-open .wb-slot input")).to_have_count(4)
    page.evaluate("focusRightField('fixed3')")
    expect(page.locator('[data-rule-id="rfixed3"]')).to_be_focused()
    page.locator('[data-rule-id="rfixed3"]').fill("7")
    page.click("#ak-toggle-edit-text")
    page.click("#ak-toggle-edit-text")
    saved = save()
    assert saved["questions"] == original["questions"]
    assert saved["rules"][2]["expected"] == 7
    assert saved["rules"][1]["accepted"] == original["rules"][1]["accepted"]
    assert saved["rules"][3]["unit"] == "厘米"
    page.once("dialog", lambda d: d.accept("整式须符合题意。"))
    page.get_by_text("改用共同判据", exact=True).click()
    assert save()["rules"][0]["basis"] == "整式须符合题意。"
    page.get_by_text("恢复原逐空判据", exact=True).click()
    assert save()["rules"] == saved["rules"]
    page.get_by_text("拆为独立解答位", exact=True).click()
    assert save()["answer_groups"] == []
    expect(badges).to_have_count(0)


if __name__ == "__main__":
    ak = key()
    ak["questions"][0]["stem"] = "看图。\n再填算式。"
    fixed = row(ak, "fixed", "□○□=□")
    ak["rules"][1]["accepted"].append("／")
    ak["rules"][3]["unit"] = "厘米"
    row(ak, "linked", "□○□=□（袋）", joint=True)
    # Start with one historical joint rule inferred from the shape and independent fixed fields.
    for field in ak["questions"][0]["fields"][:4]:
        field.update(display_template="{{slot}}", question_text="", prompt_label=field["field_id"])
    with TemporaryDirectory() as directory, sync_playwright() as pw:
        app = local_editor(directory, [ak])
        browser = pw.chromium.launch(executable_path=os.getenv("REPORT_CHROMIUM") or pw.chromium.executable_path)
        page = browser.new_page(viewport={"width": 1366, "height": 800})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        with TestClient(app) as client:
            login(page, client)
            exercise(page, app.state.store, ak, fixed)
            assert not errors, errors
        browser.close()
        print("Answer groups, draft save, reload, criteria and split passed")
