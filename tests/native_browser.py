"""Smoke check the 20-case full-window viewer after GPU evaluation."""

from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome")
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(Path("data/archive/native/thinking.html").resolve().as_uri())
    assert page.inner_text("#position") == "1 / 20"
    for mode in ("generator", "history", "random"):
        page.select_option("#mode", mode)
        print(page.inner_text("#summary"))
        seen = set()
        for i in range(20):
            seen.add(page.locator("main > small").inner_text())
            assert "including thinking" in page.inner_text("section")
            assert page.inner_text("#actual")
            page.click("#next")
        assert len(seen) == 20
    page.set_viewport_size({"width": 390, "height": 810})
    assert page.evaluate("document.body.scrollWidth <= innerWidth")
    assert not errors, errors
    browser.close()
