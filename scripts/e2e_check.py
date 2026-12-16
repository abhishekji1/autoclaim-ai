"""End-to-end check of a running AutoClaim AI app over its Gradio API.

Usage: python scripts/e2e_check.py <local-url | owner/space> [image ...]
Runs an analysis, edits an item, recomputes, and builds both reports. Exits non-zero on failure.
"""
import json
import sys
from pathlib import Path

from gradio_client import Client, handle_file

target = sys.argv[1]
imgs = sys.argv[2:] or ["tests/fixtures/hitl_cc0_101.jpg", "tests/fixtures/hitl_cc0_105.jpg"]
c = Client(target, verbose=False)
files = [handle_file(p) for p in imgs] + [None] * (6 - len(imgs))
views = ["front"] * len(imgs) + [None] * (6 - len(imgs))

out = c.predict("Swift", 2022, *files, *views, api_name="/run_analysis")
md, gallery, table, total = out[:4]
print(md, "\n", total, sep="")
rows = table["data"]
headers = table["headers"]
print("items:", len(rows), "| gallery:", len(gallery))
for r in rows[:10]:
    print("  ", dict(zip(headers, r)))
assert len(gallery) >= 1, "no annotated photos returned"
assert "Indicative estimate" in total

if rows:
    first = str(rows[0][0])
    t2, total2, _ = c.predict(first, "headlamp", "broken_lamp", "moderate", "replace", table, "Swift", api_name="/apply_edit")
    edited = dict(zip(t2["headers"], t2["data"][0]))
    assert edited["part"] == "headlamp" and edited["operation"] == "replace", edited
    print("after edit:", total2.splitlines()[0])
    table = t2

j, h = c.predict(table, "Swift", api_name="/make_reports")
rep = json.loads(Path(j).read_text(encoding="utf-8"))
assert rep["disclaimer"] and len(rep["items"]) == len(rows)
assert "Indicative estimate" in Path(h).read_text(encoding="utf-8")
print("reports OK:", rep["estimate_inr"], "| models:", rep["models"])
print("E2E PASS")
