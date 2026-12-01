"""Tar skjermbilder av appen i mobilstørrelse (krever at appen kjører lokalt).

Bruk:  python3 scripts/shots.py http://127.0.0.1:8765 demo-kode /tmp/shots
"""
import sys
import time

from playwright.sync_api import sync_playwright

base, code, out = sys.argv[1], sys.argv[2], sys.argv[3]
errors = []

FAGTEKST = """Eskalering av avvik

Forsinkelser på mer enn to uker skal varsles styringsgruppen samme dag de oppdages, sammen med konsekvens og forslag til tiltak. Prosjektleder eier avviksmeldingen.

Lederprinsipper

Ledere med mer enn tjue ansatte skal lede gjennom mellomledere og følge opp på resultater, ikke detaljer. Nye ledere får et 90-dagersprogram med faste lederlinjer og styringsrytme.
"""

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox", "--no-proxy-server"])
    ctx = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True, locale="nb-NO")
    page = ctx.new_page()
    page.on("console", lambda m: errors.append(f"{m.type}: {m.text}") if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))

    page.goto(base, wait_until="networkidle")
    page.screenshot(path=f"{out}/1-login.png")
    page.fill("#login-code", "feil")
    page.click("#login-form button")
    page.wait_for_selector("#login-error:not([hidden])")
    page.screenshot(path=f"{out}/1b-login-feil.png")
    page.fill("#login-code", code)
    page.click("#login-form button")
    page.wait_for_selector("#v-home:not([hidden])")
    page.screenshot(path=f"{out}/2-hjem-tom.png")

    page.click('#tabs button[data-view="kb"]')
    page.wait_for_selector("#v-kb:not([hidden])")
    page.screenshot(path=f"{out}/3-fagbase-tom.png")
    page.click("#kb-paste-toggle")
    page.fill("#kb-paste-title", "Lederhåndbok 2026")
    page.fill("#kb-paste-text", FAGTEKST)
    page.click("#kb-paste button[type=submit]")
    page.wait_for_selector("#kb-docs .row")
    page.fill("#kb-q", "Hva gjør vi når et prosjekt blir forsinket?")
    page.click("#kb-search button")
    page.wait_for_selector("#kb-hits li")
    time.sleep(0.3)
    page.screenshot(path=f"{out}/4-fagbase.png", full_page=True)

    page.click('#tabs button[data-view="setup"]')
    page.wait_for_selector("#v-setup:not([hidden])")
    page.fill("#set-scenario", "Intervju for stilling som avdelingsleder med personalansvar for førti. Panelet består av direktør, HR-leder og tillitsvalgt.")
    page.click("#setup-form button[type=submit]")
    page.click("#btn-diag-llm")
    time.sleep(0.6)
    page.screenshot(path=f"{out}/5-oppsett.png", full_page=True)

    page.click('#tabs button[data-view="home"]')
    page.wait_for_selector("#v-home:not([hidden])")
    time.sleep(0.2)
    page.screenshot(path=f"{out}/6-hjem.png")

    page.click("#btn-demo")
    page.wait_for_selector("#v-live:not([hidden])")
    time.sleep(1.0)
    page.screenshot(path=f"{out}/7-live-lytter.png")
    page.wait_for_selector("#cue.is-early:not([hidden])", timeout=40000)
    page.screenshot(path=f"{out}/8-live-tidlig.png")
    page.wait_for_selector("#latency:not([hidden])", timeout=40000)
    time.sleep(0.5)
    page.screenshot(path=f"{out}/9-live-klar.png")
    page.wait_for_selector("#now:not([hidden])", timeout=40000)
    time.sleep(3.6)
    page.screenshot(path=f"{out}/10-live-svarer.png")
    page.click("#drawer-toggle")
    time.sleep(0.3)
    page.screenshot(path=f"{out}/11-live-transkript.png")
    page.click("#drawer-toggle")
    page.wait_for_selector("#summary:not([hidden])", timeout=90000)
    time.sleep(0.3)
    page.screenshot(path=f"{out}/12-oppsummering.png")
    page.click("#summary-close")
    page.wait_for_selector("#v-home:not([hidden])")

    # liggende/bred skjerm
    wide = browser.new_context(viewport={"width": 1280, "height": 800}, locale="nb-NO", storage_state=ctx.storage_state())
    wp = wide.new_page()
    wp.goto(base, wait_until="networkidle")
    wp.screenshot(path=f"{out}/13-bred.png")
    browser.close()

print("konsoll:", errors or "ingen feil")
