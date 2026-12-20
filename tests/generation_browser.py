"""Open the offline generation review and exercise real data, navigation and trace filters."""

from pathlib import Path
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome")
    page = b.new_page(viewport=dict(width=1180, height=860))
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(
        Path("data/paired/generations.html").resolve().as_uri() + "#4-1d38cece-32"
    )
    assert page.locator("#draws button.active").inner_text() == "32"
    assert "Score changed" in page.inner_text("#trace")
    assert "Susan Bailey" in page.inner_text("#mail")
    page.locator("#draws button").first.click()
    assert "Original · Match" in page.inner_text("#trace")
    assert page.locator("#reply mark").count() == 1
    assert "unavailable" in page.inner_text("#answer")
    page.click("#promptTab")
    assert "Susan Bailey" in page.inner_text("#prompt")
    assert "Reconstructed" in page.inner_text("#origin")
    page.click("#jump")
    assert page.is_visible("#thought")
    thought = page.text_content("#thought")
    assert thought.strip()
    assert page.locator("#mail details[open]").count() > 0
    page.click("#promptTab")
    prompt = page.text_content("#prompt")
    assert prompt.startswith("<|im_start|>system\n")
    assert prompt.endswith("<|im_start|>assistant\n<think>\n")
    assert "Verified" in page.inner_text("#origin")
    page.locator("#draws button").nth(1).click()
    assert page.text_content("#thought") != thought
    assert page.text_content("#prompt") == prompt
    page.set_viewport_size(dict(width=390, height=760))
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
    page.click("#contextTab")
    page.select_option("#set", "diff")
    assert "Score changed" in page.inner_text("#trace")
    page.select_option("#set", "all")
    print(page.inner_text("#total"))
    page.select_option("#status", "all_wrong")
    assert page.locator("#draws button.yes").count() == 0
    page.fill("#search", "not-in-any-email-xx773")
    assert page.is_visible("#empty")
    page.fill("#search", "")
    page.select_option("#set", "featured")
    page.select_option("#status", "")
    page.set_viewport_size(dict(width=390, height=760))
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
    assert not errors, errors
    b.close()
