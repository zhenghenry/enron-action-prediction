"""Run after frozen_review.py has generated the local comparison."""
from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome")
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.goto(Path("data/archive/frozen/comparison.html").resolve().as_uri())
    page.fill("#search", "00fcf67097")
    assert "Mary Cook" in page.inner_text("#actual")
    assert "1 / 1" in page.inner_text("#position")
    print(page.inner_text("section"))
    page.fill("#search", "")
    for mode in ("history", "random", "recent", "bm25"):
        page.select_option("#mode", mode)
        page.select_option("#filter", label="Action changed")
        print(mode, page.inner_text("#position"))
        assert page.locator("section article").count() == 2
        page.click("#next")
        page.click("#prev")
    page.set_viewport_size({"width": 390, "height": 810})
    assert page.evaluate("document.body.scrollWidth <= innerWidth")
    assert not errors, errors
    browser.close()
