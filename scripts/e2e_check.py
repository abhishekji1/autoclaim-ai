"""End-to-end check of a running AutoClaim AI v2 app over its Gradio API.

Usage: python scripts/e2e_check.py <local-url | owner/space> [image ...]
Runs an analysis (photos only, no view entry), edits an item, builds the Word and PDF reports with test
details, and checks that missing details and a make/model mismatch are refused. Exits non-zero on failure.
"""
import sys
from pathlib import Path

from gradio_client import Client, handle_file

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

target = sys.argv[1]
imgs = sys.argv[2:] or ["tests/fixtures/hitl_cc0_101.jpg", "tests/fixtures/hitl_cc0_105.jpg"]
MAKE, MODEL = "Hyundai", "Creta"  # a segment-estimate model
DETAILS = ["Dealer / workshop", "E2E Test Customer", "9876543210", "e2e@example.com", "Test City",
           "KL 07 CD 4321", "SX", "Petrol", "15000", "Test Insurance", "POL-1", "CLM-1", "2026-12-01",
           "Test City", "Front collision (e2e test)", "E2E Advisor", "Test Dealer", "9123456789"]
c = Client(target, verbose=False, httpx_kwargs={"timeout": 120})
files = [handle_file(p) for p in imgs] + [None] * (6 - len(imgs))

out = c.predict(MAKE, MODEL, 2023, *files, api_name="/run_analysis")
md, gallery, table, total = out[:4]
print(md, "\n", total, sep="")
rows, headers = table["data"], table["headers"]
print("items:", len(rows), "| gallery:", len(gallery))
for r in rows[:10]:
    print("  ", dict(zip(headers, r)))
assert len(gallery) >= 1, "no annotated photos returned"
assert "Indicative estimate" in total
assert "detected view" in md, "view should be detected, not entered"
assert "side" in headers and "price_basis" in headers, headers

if rows:
    first = str(rows[0][0])
    t2, total2, _ = c.predict(first, "headlamp", "left", "broken_lamp", "moderate", "replace", table, MAKE, MODEL,
                              api_name="/apply_edit")
    edited = dict(zip(t2["headers"], t2["data"][0]))
    assert edited["part"] == "headlamp" and edited["side"] == "left" and edited["operation"] == "replace", edited
    print("after edit:", total2.splitlines()[0])
    table = t2

docx_p, pdf_p, msg = c.predict(table, MAKE, MODEL, *DETAILS, api_name="/make_reports")
print(msg)
assert Path(docx_p).suffix == ".docx" and Path(pdf_p).suffix == ".pdf"
assert Path(pdf_p).read_bytes()[:5] == b"%PDF-"
try:
    import docx  # python-docx, in requirements.txt

    text = "\n".join(p.text for p in docx.Document(docx_p).paragraphs)
    assert "INDICATIVE ESTIMATE ONLY" in text.upper(), "disclaimer missing from the Word report"
except ImportError:
    assert Path(docx_p).read_bytes()[:2] == b"PK"
print("reports OK:", Path(docx_p).name, Path(pdf_p).name)

for args, why in [((table, MAKE, MODEL, "Vehicle owner", "Name", "", *[""] * 15), "missing mobile"),
                  ((table, "Tata", MODEL, *DETAILS), "make/model mismatch")]:
    try:
        c.predict(*args, api_name="/make_reports")
    except Exception as exc:  # gradio_client raises AppError for gr.Error
        print(f"refused ({why}):", str(exc)[:80])
    else:
        raise AssertionError(f"report was built despite {why}")
print("E2E PASS")
