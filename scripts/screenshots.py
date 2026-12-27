"""Take the README screenshots from the running dashboard (pip install playwright).

Start the API on port 8000 and `npm run preview` on 4173 first. Every picture shows live output.
"""

from __future__ import annotations

import argparse

from playwright.sync_api import sync_playwright

from terrascope.utils.paths import project_root

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:4173")
    parser.add_argument("--example", default="River", help="reference class to classify")
    parser.add_argument("--no-basemap", action="store_true", help="when map tiles are blocked")
    args = parser.parse_args()
    out = project_root() / "docs" / "images"
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="chrome",
            args=["--no-sandbox", "--use-gl=swiftshader", "--enable-unsafe-swiftshader"],
        )
        page = browser.new_page(viewport={"width": 1360, "height": 860})
        problems: list[str] = []
        if args.no_basemap:
            page.route("**/tile.openstreetmap.org/**", lambda r: r.abort())
        page.on("pageerror", lambda e: problems.append(str(e)))
        page.on(
            "console",
            lambda m: problems.append(m.text) if m.type == "error" and "Worker" in m.text else None,
        )
        page.goto(f"{args.url}/classification")
        page.get_by_label("Or open an example").select_option(label=args.example)
        page.get_by_role("button", name="Classify").click(timeout=30000)
        page.get_by_role("heading", name="Export").wait_for(timeout=60000)
        page.wait_for_timeout(500)
        page.screenshot(path=out / "classification.png", full_page=True)
        for path, name in (
            ("/", "overview"),
            ("/laboratory", "laboratory"),
            ("/map", "map"),
            ("/segmentation", "segmentation"),
            ("/reports", "reports"),
        ):
            page.goto(args.url + path)
            page.wait_for_timeout(4000)
            page.screenshot(path=out / f"{name}.png", full_page=True)
        page.set_viewport_size({"width": 390, "height": 844})
        for path, name in (("/classification", "mobile"), ("/laboratory", "mobile_laboratory")):
            page.goto(args.url + path)
            page.wait_for_timeout(2500)
            wide = page.evaluate("document.documentElement.scrollWidth")
            if wide > 390:
                problems.append(f"{path} overflows a phone: {wide} px")
            page.screenshot(path=out / f"{name}.png")
        browser.close()
    print("problems:", problems or "none")
