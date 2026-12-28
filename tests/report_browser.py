"""Optional Chromium smoke test. Run with uv run --with playwright python tests/report_browser.py."""
import io
import os
import socket
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn
from PIL import Image
from playwright.sync_api import expect, sync_playwright
from test_report_web import BOOK, add_duplicate, report_app


def scan_samples(store):
    def image(width, color):
        buf = io.BytesIO()
        Image.new("RGB", (width, 800), color).save(buf, format="JPEG")
        return buf.getvalue()

    # One question with two different decisions, plus a separate teacher-marked copy.
    run = store.get_submission("a-9-3", teacher_id="teacher")["run"]
    for fid, box in (("q1_f1", [.1, .2, .3, .4]), ("q1_f2", [.5, .6, .7, .8])):
        run["records"][fid].update(evidence_box=box, evidence_kind="digits")
    run["frozen_inputs"]["photo_sha256"], _ = store.store_photo_bytes(image(560, "white"))
    store.save_submission(submission_id="a-9-3", teacher_id="teacher", class_id="a", student_id="a9", run=run)
    photo = image(600, "#fffaf0")
    for student, number in [("a9", 3), ("a45", 2)]:
        sid = "archive-" + student
        event = store.record_capture_event(
            event_id=sid, teacher_id="teacher", class_id="a", device_id="fixture",
            captured_at="2026-12-16T12:00:00+08:00", roster_sha256="",
            original_bytes=photo, page_bytes_list=[photo],
        )
        store.upsert_capture_page(
            page_id=sid, event_id=sid, position=1, teacher_id="teacher", class_id="a", student_id=student,
            workbook_id=BOOK, page=number, photo_sha256=event["original_sha256"], status="archived_marked",
        )


def exercise(url):
    with sync_playwright() as pw:
        options = {"headless": True}
        if binary := os.environ.get("REPORT_CHROMIUM"):
            options["executable_path"] = binary
        browser = pw.chromium.launch(**options)
        page = browser.new_page(viewport={"width": 1366, "height": 900})
        # Keep the separate review tab's localization service out of the report test.
        page.route("**/highlight/**", lambda route: route.fulfill(
            content_type="image/svg+xml", body='<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20"/>'))
        page.set_default_timeout(6000)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("response", lambda r: errors.append(f"{r.status} {r.url}") if r.status >= 400 and
                not (r.url.endswith("/api/auth/me") and r.status == 401) and not r.url.endswith("/favicon.ico") else None)
        page.add_init_script("""window.print = () => {
          top.printed = document.body.innerText;
          window.dispatchEvent(new Event("afterprint"));
        }""")
        page.goto(url)
        page.fill("#u", "teacher")
        page.fill("#p", "fixture")
        page.click("#login-btn")
        page.click('[data-tab="summary"]')
        report = page.locator("#report")

        def shot(name):
            expect(report.locator(".rp-scores")).to_have_count(0)
            if folder := os.environ.get("REPORT_SCREENSHOTS"):
                page.screenshot(path=str(Path(folder)/f"{name}.png"))

        def click(action, value=None):
            selector = f'[data-rp="{action}"]'
            if value is not None:
                selector += f'[data-v="{value}"]'
            report.locator(selector).first.click()

        def change(name, value):
            report.locator(f'[data-rp-select="{name}"]').select_option(value)

        def fit():
            assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")

        def check_roster():
            tables = report.locator(".rp-roster table")
            viewer = report.locator(".rp-viewer")
            prev = viewer.locator('[data-scan="prev"]')
            photo = viewer.locator(".rp-sheet img")
            wrong, pending = viewer.locator(".rp-box-wrong"), viewer.locator(".rp-box-review")
            first = report.locator('tr[data-v="a1"]')
            ninth = report.locator('tr[data-v="a9"]')
            expect(tables).to_have_count(3)
            expect(tables.locator("tbody tr:first-child td:first-child")).to_have_text(["01", "16", "31"])
            expect(first).to_contain_text("错1题")  # Three wrong fields in one question.
            expect(ninth).to_contain_text("错1题")
            expect(ninth).to_contain_text("待定1题")
            expect(report.locator(".rp-seat.is-missing[data-rp]")).to_have_count(0)
            page.set_viewport_size({"width": 1366, "height": 768})
            expect(report.locator(".rp-seat").last).to_be_in_viewport(ratio=1)
            ninth.locator("td").nth(2).click()
            expect(photo).to_be_visible()
            expect(viewer).to_contain_text("09号 示例9")
            expect(photo).to_have_js_property("naturalWidth", 560)
            expect(wrong).to_have_count(1)
            expect(pending).to_have_count(1)
            expect(viewer.locator(".rp-key-wrong")).to_contain_text("第1题")
            expect(viewer.locator(".rp-key-review")).to_contain_text("第1题")
            expect(pending).to_have_css("stroke-dasharray", "8px, 5px")
            assert wrong.bounding_box()["x"] < pending.bounding_box()["x"]
            shot("scan")
            before = wrong.evaluate("el => el.getBoundingClientRect().width")
            viewer.locator('[data-scan="in"]').click()
            after = wrong.evaluate("el => el.getBoundingClientRect().width")
            assert abs(after/before - 1.5) < .01, (before, after)
            viewer.locator('[data-scan="fit"]').click()
            page.keyboard.press("ArrowRight")
            expect(viewer).to_contain_text("10号 示例10")
            expect(photo).to_be_visible()
            expect(photo).to_have_js_property("naturalWidth", 80)
            expect(wrong).to_have_count(0)
            expect(pending).to_have_count(0)
            prev.click()
            expect(pending).to_have_count(1)
            page.keyboard.press("Escape")
            expect(viewer).to_have_count(0)
            # The roster can become stale after a reassignment. Never open another child's photo.
            path = "**/api/submissions/a-9-3/scan"

            def changed(route):
                result = route.fetch().json()
                result["student_id"] = "a10"
                route.fulfill(json=result)

            page.route(path, changed)
            ninth.locator("td").first.click()
            expect(viewer).to_contain_text("请返回一页表刷新")
            expect(photo).to_have_count(0)
            page.keyboard.press("Escape")
            page.unroute(path, changed)
            # Let the previous student's response finish after navigating to the next one.
            page.evaluate("""() => {
                const send=window.fetch;
                window.fetch=async (url,opts) => {
                    if (!String(url).endsWith('/a-9-3/scan')) return send(url,opts);
                    const data=await (await send(url,opts)).json();
                    window.fetch=send;
                    return new Promise(resolve=>window.finishScan=()=>resolve(Response.json(data)));
                };
            }""")
            ninth.locator("td").first.click()
            page.wait_for_function("typeof window.finishScan === 'function'")
            viewer.locator('[data-scan="next"]').click()
            expect(photo).to_have_js_property("naturalWidth", 80)
            page.evaluate("window.finishScan()")
            expect(viewer).to_contain_text("10号 示例10")
            expect(photo).to_have_js_property("naturalWidth", 80)
            expect(wrong).to_have_count(0)
            page.keyboard.press("Escape")
            ninth.locator('[data-rp="archive"]').click()
            expect(viewer).to_contain_text("教师已批页归档")
            expect(photo).to_be_visible()
            expect(photo).to_have_js_property("naturalWidth", 600)
            expect(wrong).to_have_count(0)
            expect(pending).to_have_count(0)
            viewer.locator('[data-scan="close"]').click()
            first.locator("button").first.click()
            expect(viewer).to_contain_text("首份作业")
            expect(viewer).to_contain_text("未定位")
            expect(wrong).to_have_count(0)
            expect(prev).to_be_disabled()
            viewer.locator('[data-rp="student"]').click()
            expect(report.locator("#rp-notebook")).to_be_visible()
            expect(viewer).to_have_count(0)
            click("tab", "page")
            change("page", "2")
            report.locator(".rp-seat.is-archived").locator("td").first.click()
            expect(viewer).to_contain_text("教师已批页归档")
            expect(photo).to_be_visible()
            page.keyboard.press("Escape")
            change("page", "3")
            page.set_viewport_size({"width": 840, "height": 850})
            expect(tables).to_have_count(2)
            expect(tables.locator("tbody tr:first-child td:first-child")).to_have_text(["01", "24"])
            fit()
            page.set_viewport_size({"width": 390, "height": 844})
            expect(tables).to_have_count(1)
            click("filter", "review")
            expect(report.locator(".rp-seat")).to_have_count(7)
            ninth.locator("td").first.click()
            expect(photo).to_be_visible()
            expect(wrong).to_have_count(1)
            expect(pending).to_have_count(1)
            fit()
            shot("mobile-scan")
            prev.click()
            expect(viewer).to_contain_text("02号 示例2")
            expect(photo).to_be_visible()
            expect(photo).to_have_js_property("naturalWidth", 80)
            expect(prev).to_be_disabled()
            viewer.locator('[data-scan="close"]').click()
            expect(report.locator(".rp-seat")).to_have_count(7)
            click("filter", "")
            page.set_viewport_size({"width": 1366, "height": 900})
            click("full")
            page.wait_for_function("document.fullscreenElement?.id === 'report'")
            ninth.locator("button").first.click()
            expect(photo).to_have_js_property("naturalWidth", 560)
            expect(pending).to_have_count(1)
            viewer.locator('[data-scan="close"]').click()
            click("full")
            page.wait_for_function("!document.fullscreenElement")

        try:
            expect(report.locator(".rp-seat")).to_have_count(45)
            expect(report.locator('[data-rp-select="page"]')).to_have_value("3")
            expect(report.locator(".rp-heat tbody tr")).to_have_count(45)
            shot("page")
            check_roster()
            click("lesson")
            expect(report.locator(".rp-lesson")).to_be_visible()
            assert "示例" not in report.inner_text()
            assert report.locator("a, [data-rp='photo'], .rp-seat").count() == 0
            expect(report).not_to_contain_text("参考答案")
            click("reveal")
            expect(report).to_contain_text("参考答案")
            shot("lesson")
            click("lesson", "1")
            expect(report).not_to_contain_text("参考答案")
            click("endLesson")
            with page.expect_request(lambda r: "/api/review/exceptions" in r.url) as info:
                click("review")
            assert "class_id=a" in info.value.url and "page=3" in info.value.url
            page.click('[data-tab="summary"]')
            change("page", "4")
            expect(report.locator(".rp-seat.is-missing")).to_have_count(45)
            click("bankPage")
            expect(report.locator(".ppr-item")).to_have_count(4)
            click("tab", "page")
            change("page", "3")
            click("filter", "missing")
            expect(report.locator(".rp-seat")).to_have_count(1)
            click("filter", "")
            click("mode")
            click("photo")
            expect(page.locator("#img-preview-modal")).to_be_visible()
            page.wait_for_function("document.getElementById('img-modal-pic').naturalWidth === 80")
            page.evaluate("closePreviewModal()")
            click("filter", "dup")
            report.get_by_text("重复 ×2", exact=True).click()
            modal = page.locator("#reassign-student-modal")
            second = modal.locator(".submission-actions").nth(1)
            expect(second.locator("button")).to_have_text(["改页码", "删除该页", "看原图"])
            page.set_viewport_size({"width": 390, "height": 740})
            assert modal.evaluate("el => el.firstElementChild.scrollWidth <= el.firstElementChild.clientWidth")
            shot("duplicate")
            second.get_by_text("看原图").click()
            page.locator("#img-preview-modal").get_by_text("✕").click()
            page.once("dialog", lambda dialog: dialog.dismiss())
            second.get_by_text("删除该页").click()
            expect(modal).to_be_visible()
            page.once("dialog", lambda dialog: dialog.accept())
            with page.expect_request("**/api/submissions/second/discard-duplicate"):
                second.get_by_text("删除该页").click()
            expect(modal).to_have_count(0)
            expect(report.locator('[data-rp="filter"][data-v="dup"]')).to_have_text("重复 0")
            page.set_viewport_size({"width": 1366, "height": 900})
            click("filter", "")
            click("reassign", "a1")
            expect(modal.locator("[data-discard]")).to_have_count(0)
            modal.get_by_text("取消", exact=True).click()
            click("mode")
            click("question")
            expect(report.locator(".rp-question[open]")).to_have_count(1)
            page.on("dialog", lambda dialog: dialog.accept())
            click("classPractice")
            expect(report.locator(".ppr-note")).to_contain_text("演示一班")
            expect(report.locator(".ppr-total")).to_contain_text("6 题")
            report.locator('[data-ppr="restore"]').click()
            click("tab", "page")
            change("page", "1")
            click("tab", "book")
            change("peer", "b")
            expect(report.locator(".rp-right").first).to_contain_text("演示二班")
            shot("book")
            expect(report.locator(".rp-ring")).to_contain_text("135 人页")
            change("period", "2026-12-14 至 2026-12-20")
            expect(report.locator(".rp-ring")).to_contain_text("45 人页")
            expect(report.locator(".rp-chart circle")).to_have_count(2)
            change("period", "")
            click("repeat")
            expect(report.locator("#rp-notebook")).to_contain_text("加法")
            click("tab", "topic")
            click("dimension", "competencies")
            expect(report.locator(".rp-topics")).to_contain_text("数感")
            shot("topic")
            click("student", "a1")
            expect(report.locator(".rp-mistake")).to_have_count(9)
            expect(report.locator("#rp-notebook")).to_contain_text("<示例>")
            change("range", "1")
            expect(report.locator(".rp-mistake")).to_have_count(3)
            shot("notebook")
            page.emulate_media(media="print")
            click("print")
            text = page.evaluate("printed")
            assert "订正与思路" in text and "个人学情" not in text
            page.emulate_media(media="screen")
            click("practice")
            expect(report.locator(".ppr-total")).to_contain_text("6 题")
            report.locator(".ppr input[type='number']").fill("9")
            report.locator('[data-ppr="again"]').click()
            expect(report.locator(".ppr-total")).to_contain_text("7 题")
            expect(report.locator(".ppr-warn").first).to_contain_text("匹配不足")
            shot("paper")
            for action in ["print", "key"]:
                page.evaluate("window.printed = ''")
                report.locator(f'[data-ppr="{action}"]').click()
                page.wait_for_function("window.printed.length>0")
                text = page.evaluate("printed")
                assert ("参考答案" in text) == (action == "key"), text[:60]
                assert "示例1" not in text
            report.locator('[data-ppr="restore"]').click()
            report.locator('[data-ppr="add"]').first.click()
            expect(report.locator(".ppr-total")).to_contain_text("1 题")
            page.set_viewport_size({"width": 390, "height": 844})
            for tab in ("paper", "student", "topic", "book", "page"):
                click("tab", tab)
                fit()
                shot("mobile-"+tab)
            change("class", "c")
            expect(report).to_contain_text("暂无采集记录")
            click("tab", "student")
            expect(report).to_contain_text("添加学生")
            page.click("#logout-btn")
            expect(report).to_be_empty()
            assert not errors, errors
        except Exception:
            shot("failure")
            print("errors", errors, report.inner_text()[:220])
            raise
        finally:
            browser.close()


if __name__ == "__main__":
    with TemporaryDirectory() as directory, socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        app = report_app(directory, size=45)
        add_duplicate(app.state.store)
        scan_samples(app.state.store)
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(150):
                if server.started:
                    break
                time.sleep(.02)
            exercise(f"http://127.0.0.1:{sock.getsockname()[1]}")
            print("Browser report workflow passed")
        finally:
            server.should_exit = True
            thread.join(5)
