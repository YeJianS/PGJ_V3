"""Optional browser check: uv run --with playwright python tests/review_browser.py"""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import socket
import threading
import time

import uvicorn
from playwright.sync_api import expect, sync_playwright

from test_report_web import report_app


def exercise(url):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("REPORT_CHROMIUM") or pw.chromium.executable_path)
        page = browser.new_page(viewport={"width": 1366, "height": 800})
        errors, writes = [], []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("request", lambda r: writes.append(r.post_data_json) if r.url.endswith("override") else None)
        page.route("**/highlight/**", lambda route: route.fulfill(
            content_type="image/svg+xml", body='<svg xmlns="http://www.w3.org/2000/svg" width="240" height="140"/>'))
        page.set_default_timeout(5000)
        page.goto(url)
        page.fill("#u", "teacher")
        page.fill("#p", "fixture")
        page.click("#login-btn")
        menu = page.locator("#review-options")
        bar = page.locator("#review-filter summary")

        def count(n):
            expect(page.locator("#review-count")).to_have_text(f"共 {n} 格")

        def choose(text):
            menu.get_by_text(text, exact=True).click()

        def sticky(width):
            page.set_viewport_size({"width": width, "height": 740})
            page.mouse.move(width-20, 650)
            page.mouse.wheel(0, 1600)
            page.wait_for_function("""() => scrollY > 600 && Math.abs(
                document.querySelector('header').getBoundingClientRect().bottom -
                document.querySelector('#review-filter').getBoundingClientRect().top) < 2""")
            bar.click()
            expect(menu).to_be_visible()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            box = menu.bounding_box()
            assert box["x"] >= 0 and box["x"] + box["width"] <= width and box["y"] + box["height"] <= 740
            if folder := os.getenv("REPORT_SCREENSHOTS"):
                page.screenshot(path=str(Path(folder) / f"review-{width}.png"))
            page.keyboard.press("Escape")
            expect(menu).to_be_hidden()

        count(11)
        expect(page.locator("#burden-metrics")).to_have_count(0)
        expect(page.locator("#tab-exceptions")).not_to_contain_text("折算40人班耗时")
        if folder := os.getenv("REPORT_SCREENSHOTS"):
            page.screenshot(path=str(Path(folder) / "review-top.png"))
        bar.click()
        choose("自动判错")
        count(12)
        with page.expect_request("**/api/review/exceptions?*include_correct=1*"):
            choose("自动判对")
        count(192)
        choose("收起")
        sticky(1366)
        sticky(390)
        bar.click()
        choose("待定")
        count(4)
        choose("未确认")
        choose("收起")
        assert not writes
        page.locator(".stu-card").first.get_by_text("✓ 判对").click()
        count(3)
        bar.click()
        choose("已确认")
        count(0)
        choose("判对")
        count(1)
        choose("恢复默认")
        count(11)
        choose("自动判对")
        choose("需人工核对")
        choose("未确认")
        count(180)
        choose("收起")
        page.locator(".group-head").first.get_by_text("确认当前 (21)").click()
        count(159)
        assert len(writes) == 2 and len(writes[1]["items"]) == 21
        assert all(it["field_id"] == "q1_f1" and it["submission_id"] not in {"a-1-1", "a-5-1", "a-9-1"}
                   for it in writes[1]["items"])
        bar.click()
        choose("已确认")
        count(21)
        page.locator("header h1").click()
        expect(menu).to_be_hidden()
        page.route("**/api/review/exceptions?*", lambda route: route.abort(), times=1)
        page.get_by_role("button", name="演示二班").click()
        expect(page.locator("#review-count")).to_have_text("加载失败")
        expect(page.locator(".stu-card")).to_have_count(0)
        page.get_by_role("button", name="重试").click()
        count(12)
        expect(page.locator("#class-filter-pills .active")).to_have_text("演示二班")
        bar.click()
        choose("恢复默认")
        count(2)
        choose("收起")
        page.get_by_role("button", name="空班").click()
        count(0)
        expect(page.locator("#exception-groups")).to_contain_text("没有符合条件的作答")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    with TemporaryDirectory() as directory, socket.socket() as sock:
        app = report_app(directory, size=13, pages=1, width=8)
        store = app.state.store
        run = store.get_submission("a-1-1", teacher_id="teacher")["run"]
        run["records"]["q1_f1"]["review_required"] = False
        store.save_submission(submission_id="a-1-1", teacher_id="teacher", class_id="a", student_id="a1", run=run)
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(150):
                if server.started:
                    break
                time.sleep(.02)
            exercise(f"http://127.0.0.1:{sock.getsockname()[1]}")
            print("Browser review workflow passed")
        finally:
            server.should_exit = True
            thread.join(5)
