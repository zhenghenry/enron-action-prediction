"""Run with Playwright and a local Chrome install."""

import json
from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1200, "height": 870})
    page.set_default_timeout(2400)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(Path("data/review.html").resolve().as_uri())
    for i in range(24):
        assert page.locator("#number").inner_text() == f"{i + 1} / 24"
        assert not page.locator("mark,#mail,#rationale").count()
        page.fill("#before", "one")
        page.click("#reveal")
        assert page.locator("#mail").count() and not page.locator("mark").count()
        page.fill("#after", "two")
        page.click("#reveal")
        assert page.locator("mark").inner_text()
        page.click('[data-v="Unclear"]')
        page.click("#rationale summary")
        if i == 0:
            page.screenshot(path="data/preview.png", full_page=True)
        if i < 23:
            page.click("#next")
    page.set_viewport_size({"width": 375, "height": 740})
    for k in [
        "Decision",
        "Detail",
        "Scheduling",
        "Task assignment",
        "Information request",
        "Approval",
    ]:
        page.select_option("#filter", k)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), k
    with page.expect_download() as a:
        page.click("#export")
    results = json.loads(a.value.path().read_text())
    assert len(results) == 24 and all(
        v["before"] == "one" and v["after"] == "two" and v["verdict"] == "Unclear"
        for v in results.values()
    )
    assert not errors, errors
    print("24 staged reveals, filters and export passed")
    browser.close()
