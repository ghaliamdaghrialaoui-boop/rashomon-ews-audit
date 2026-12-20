# Render Figure 1 from its SVG source
import os
from playwright.sync_api import sync_playwright

here = os.path.dirname(os.path.abspath(__file__))
svg = open(os.path.join(here, "fig1_audit_framework.svg"), encoding="utf-8").read()
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1600, "height": 900}, device_scale_factor=2)
    pg.set_content(f'<html><body style="margin:0">{svg}</body></html>')
    pg.screenshot(path=os.path.join(here, "fig1_audit_framework.png"), clip={"x": 0, "y": 0, "width": 1600, "height": 900})
    b.close()
