"""Check generated review artifact with optional Playwright + local Chrome."""

import json
from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1250, "height": 850})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(Path("data/archive/review.html").resolve().as_uri())
    page.set_default_timeout(3000)
    page.evaluate("""() => {
      if (rows.length!==100) throw Error('review count')
      for(let i=0;i<rows.length;i++){
        let x=rows[i];pos=i;render()
        if(document.querySelector('#mail,#rationale')||document.body.innerText.includes('Shared reply terms'))throw Error('early reveal')
        $('before').value='prediction';$('before').dispatchEvent(new Event('input'))
        $('reveal').click()
        if(!document.querySelector('#mail')||!x.memory.length)throw Error('missing memory')
        $('after').value='prediction 2';$('after').dispatchEvent(new Event('input'))
        $('reveal').click()
        if(!$('right').textContent.includes(x.reply))throw Error('missing reply')
        document.querySelector('[data-v]').click()
        if(!$('rationale').textContent.includes(x.cue))throw Error('missing cue')
      }
    }""")
    assert page.locator("#right input[type=checkbox]").count() > 0
    page.locator("#right details summary").first.click()
    page.locator("#right input[type=checkbox]").first.check()
    page.get_by_text("Verify selected actions").click()
    with page.expect_download() as gold:
        page.click("#gold")
    assert json.loads(gold.value.path().read_text())["verified"]
    page.select_option("#filter", "Approval")
    page.set_viewport_size({"width": 375, "height": 785})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    with page.expect_download() as d:
        page.click("#export")
    reviews = json.loads(d.value.path().read_text())
    assert len(reviews) == 100 and all(
        v["after"] == "prediction 2" for v in reviews.values()
    )
    assert not errors, errors
    browser.close()
    print("Checked 100 archive examples and exported reviews.")
