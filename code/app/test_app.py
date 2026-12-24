"""Headless check of the app page (Playwright, Chromium), from file://.

python code/app/test_app.py [index.html] [--shots DIR] [--day 2019-10-24]
Checks: no console errors or page errors, model switch, day stepping by keyboard,
clicking a cell fills the panel (explanation bars, inputs, template text whose
numbers all come from the panel's data), zoom, the month capture rates against
results/map_oct2019.json. Saves desktop (1400x900), phone (390x844) and dark-mode
screenshots.
"""
import json
import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("WILDFIRE_WORK", Path.home() / "wildfire_work"))
args = sys.argv[1:]
page_path = Path(args[0]).resolve() if args and not args[0].startswith("--") else REPO / "index.html"
shots = Path(args[args.index("--shots") + 1]) if "--shots" in args else WORK
DAY = args[args.index("--day") + 1] if "--day" in args else "2019-10-24"
url = page_path.as_uri()
ok, fails = [], []


def check(name, cond, info=""):
    (ok if cond else fails).append(f"{name}{(': ' + str(info)) if info else ''}")


def cell_xy(page, cell):
    return page.evaluate("""c=>{const a=__app,p=a.proj,v=a.view,D=a.D;
      const x=(p.ox+(D.cells.lo[c]-p.x0)*p.k*p.s)*p.z+v.x, y=(p.oy+(p.y1-D.cells.la[c])*p.s)*p.z+v.y;
      const r=document.getElementById('map').getBoundingClientRect();return [r.left+x,r.top+y];}""", cell)


with sync_playwright() as pw:
    br = pw.chromium.launch()
    for vw, vh, name, scheme in [(1400, 900, "desktop", "light"), (390, 844, "phone", "light"), (1400, 900, "dark", "dark")]:
        ctx = br.new_context(viewport={"width": vw, "height": vh}, color_scheme=scheme,
                             device_scale_factor=1 if name != "phone" else 2, has_touch=(name == "phone"))
        page = ctx.new_page()
        errs, failed = [], []
        page.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errs.append(str(e)))
        page.on("requestfailed", lambda r: failed.append(r.url))
        page.goto(url, wait_until="load")
        page.wait_for_function("window.__app && window.__app.D && document.getElementById('dayLabel').textContent.includes('2019')")
        page.wait_for_timeout(500)
        label = page.text_content("#dayLabel")
        check(f"{name}: loads from file://, day label", "October 2019" in label, label)
        if name == "desktop":
            met = json.loads((WORK / "results" / "map_oct2019.json").read_text())["models"]
            title = page.text_content("#monthTitle")
            want = (round(100 * met["RF_best_v3"]["capture"]["top10_per_day"]), round(100 * met["RF_best_v3"]["capture"]["top20_per_day"]))
            check("RF default: month capture matches E17b", f"held {want[0]}%" in title and f"held {want[1]}%" in title, title)
            check("RF button pressed", page.get_attribute("#seg button[data-m=rf]", "aria-pressed") == "true")
            page.click("#seg button[data-m=lgb]")
            page.wait_for_timeout(200)
            title = page.text_content("#monthTitle")
            want = (round(100 * met["chosen"]["capture"]["top10_per_day"]), round(100 * met["chosen"]["capture"]["top20_per_day"]))
            check("model switch to LightGBM: month capture matches E17", f"held {want[0]}%" in title and f"held {want[1]}%" in title, title)
            s = [page.text_content(f"#{k}") for k in ("sFires", "s10", "s20", "sExp")]
            fd = json.loads((WORK / "results" / "map_oct2019.json").read_text())["figure_days"]["24"]
            want = [str(fd["in_top10"]), str(fd["in_top20"]), f"{fd['expected_fires']:.1f}"]
            check(f"LightGBM 24 Oct day stats match E17 figure day ({fd['fire_celldays']} cells, {want[0]} top-10, "
                  f"{want[1]} top-20, {want[2]} expected)",
                  s[1:] == want and f"{fd['fire_celldays']} cells" in page.text_content("#sFiresL"), s)
            page.click("#moreModels summary")
            page.click("#seg2 button[data-m=v1both]")
            page.wait_for_timeout(200)
            check("prototype model shows", "prototype" in page.text_content("#about").lower())
            page.click("#seg button[data-m=rf]")
            # keyboard day stepping
            page.click("h1")
            d0 = page.evaluate("__app.day")
            page.keyboard.press("ArrowRight")
            d1 = page.evaluate("__app.day")
            page.keyboard.press("ArrowLeft")
            check("keyboard ArrowRight/Left steps the day", d1 == d0 + 1 and page.evaluate("__app.day") == d0, (d0, d1))
            # pick the riskiest cell of the day under the RF and click it
            page.evaluate(f"__app.setPos(__app.D.days.indexOf('{DAY}'))")
            cell = page.evaluate("""()=>{const o=__app.mod('rf'),D=__app.D,b=__app.day*D.n;let best=0;
              for(let i=0;i<D.n;i++)if(o.p[b+i]>o.p[b+best])best=i;return best;}""")
            x, y = cell_xy(page, cell)
            page.mouse.click(x, y)
            page.wait_for_timeout(200)
            check("click selects the cell", page.evaluate("__app.sel") == cell, (page.evaluate("__app.sel"), cell))
            check("cell panel visible", page.is_visible("#cellBody"))
            nbars = page.locator("#xpl .xb .nm").count()
            check("5 explanation bars", nbars == 5, nbars)
            check("inputs listed", page.locator("#cellDl dt").count() >= 15)
            page.evaluate("window.scrollTo(0,0)")
            page.screenshot(path=str(shots / "app_v2_desktop.png"))
            page.click("#askBtn")
            page.wait_for_timeout(300)
            txt = page.text_content("#askOut")
            bad = page.evaluate("t=>__app.checkNumbers(t,__app.cellFacts(__app.sel))", txt)
            check("Explain this cell writes a template text", len(txt) > 80, txt[:120])
            check("every number in the text comes from the panel data", not bad, bad)
            print("\nEXPLAIN TEXT:", txt, "\n")
            page.screenshot(path=str(shots / "app_v2_desktop_explain.png"))
            # zoom
            page.click("#zin")
            z = page.evaluate("__app.view.z")
            page.mouse.move(x, y)
            page.mouse.wheel(0, -400)
            page.wait_for_timeout(100)
            z2 = page.evaluate("__app.view.z")
            check("zoom button and wheel zoom", z > 1 and z2 > z, (z, z2))
            page.screenshot(path=str(shots / "app_v2_desktop_zoom.png"))
            page.click("#zreset")
            page.click("#lvBtn")
            check("levels tooltip opens", page.is_visible("#lvPop"))
            page.screenshot(path=str(shots / "app_v2_desktop_levels.png"))
            page.keyboard.press("Escape")
            page.screenshot(path=str(shots / "app_v2_desktop_full.png"), full_page=True)
        else:
            page.evaluate(f"__app.setPos(__app.D.days.indexOf('{DAY}'))")
            cell = page.evaluate("""()=>{const o=__app.mod('rf'),D=__app.D,b=__app.day*D.n;let best=0;
              for(let i=0;i<D.n;i++)if(o.p[b+i]>o.p[b+best])best=i;return best;}""")
            x, y = cell_xy(page, cell)
            if name == "phone":
                page.screenshot(path=str(shots / "app_v2_phone.png"))
                page.touchscreen.tap(x, y)
            else:
                page.mouse.click(x, y)
            page.wait_for_timeout(200)
            check(f"{name}: tap/click fills the panel", page.is_visible("#cellBody"))
            page.screenshot(path=str(shots / f"app_v2_{name}_full.png"), full_page=True)
            if name == "dark":
                page.screenshot(path=str(shots / "app_v2_dark.png"))
            sw = page.evaluate("document.documentElement.scrollWidth")
            check(f"{name}: no horizontal overflow", sw <= vw + 1, sw)
        check(f"{name}: no console errors", not errs, errs[:3])
        if failed:
            print(f"{name}: failed requests (network):", failed[:3])
        ctx.close()
    br.close()
print("\n".join("PASS " + s for s in ok))
print("\n".join("FAIL " + s for s in fails))
sys.exit(1 if fails else 0)
