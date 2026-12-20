"""Optional local check with Playwright installed."""

from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(Path("data/control.html").resolve().as_uri())
    page.set_default_timeout(2500)
    for i in range(20):
        assert page.locator("#status").inner_text() == f"{i + 1} / 20"
        page.click("#reveal")
        page.click("button[data-v=Unsure]")
        if i != 19:
            page.click("#next")
    page.select_option("#filter", "Approval")
    assert page.locator("#status").inner_text() == "1 / 4"
    page.set_viewport_size({"width": 375, "height": 720})
    page.click("#reveal")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    with page.expect_download() as d:
        page.click("#download")
    assert d.value.suggested_filename == "enron-review.json"
    assert not errors, errors
    print(page.locator("#progress").inner_text())
    browser.close()
