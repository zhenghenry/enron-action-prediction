"""Check the offline audit report against the recorded viewer snapshot."""

import json
from pathlib import Path

from playwright.sync_api import sync_playwright

root = Path("data/paired")
cases = json.JSONDecoder().raw_decode(
    (root / "generations.html").read_text().split("const {cases,system}=")[1]
)[0]["cases"]
by_code = {c["code"]: c for c in cases}
sample = json.loads((root / "audit/sample.json").read_text())
for a in sample:
    c = by_code[a["code"]]
    assert c["ctx"] == a["ctx"] and c["reply"] == a["reply"]
    for d in a["draws"]:
        orig = c["draws"][d["draw"] - 1]
        assert d["original"] == orig["original"] and d["actions"] == orig["actions"]
        assert not orig["truncated"]
with sync_playwright() as w:
    b = w.chromium.launch(channel="chrome")
    p = b.new_page(viewport={"width": 390, "height": 780})
    errors = []
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.goto((root / "audit/index.html").resolve().as_uri())
    assert p.evaluate("rows.length") == 220
    assert p.evaluate("document.documentElement.scrollWidth") <= 390
    for val in p.locator("#filter option").evaluate_all("(els)=>els.map(e=>e.value)"):
        p.select_option("#filter", val)
        p.click("#next")
        assert (
            p.inner_text("#reply")
            and p.inner_text("#prediction")
            and p.inner_text("#note")
        )
    assert not errors
    b.close()
