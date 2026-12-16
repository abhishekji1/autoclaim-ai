"""Indicative INR pricing from data/price_catalogue.csv. Not validated; every number is a range.

Item range = (parts + labour) x (1 + GST). For painted body panels, `repair` and `replace` also include the
panel's `paint` row, because a dent repair or a new panel is refinished before handover.
The estimate total is the sum of item minimums and the sum of item maximums.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

CATALOGUE = Path(__file__).resolve().parent.parent / "data" / "price_catalogue.csv"
MODELS = ["Swift", "Baleno", "i20", "Nexon", "XUV700"]
OPERATIONS = ["repair", "paint", "replace"]
PAINTED_PARTS = {
    "front_bumper", "rear_bumper", "bonnet", "front_door", "rear_door", "fender",
    "quarter_panel", "boot_lid", "roof", "rocker_panel",
}
REQUIRED_COLUMNS = [
    "model", "part", "operation", "parts_min_inr", "parts_max_inr", "labour_min_inr",
    "labour_max_inr", "gst_pct", "source_url", "source_status", "notes",
]


@dataclass(frozen=True)
class Row:
    model: str
    part: str
    operation: str
    parts_min: float
    parts_max: float
    labour_min: float
    labour_max: float
    gst_pct: float
    source_url: str
    source_status: str

    def total(self) -> tuple[float, float]:
        g = 1 + self.gst_pct / 100
        return (self.parts_min + self.labour_min) * g, (self.parts_max + self.labour_max) * g


@dataclass
class Quote:
    min_inr: int
    max_inr: int
    rows: list[Row]
    note: str = ""

    @property
    def priced(self) -> bool:
        return bool(self.rows)

    @property
    def sourced(self) -> bool:
        return bool(self.rows) and all(r.source_status == "sourced" for r in self.rows)


@lru_cache(maxsize=4)
def load_catalogue(path: str | None = None) -> dict[tuple[str, str, str], Row]:
    p = Path(path) if path else CATALOGUE
    with open(p, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"price catalogue missing columns: {missing}")
        out: dict[tuple[str, str, str], Row] = {}
        for r in reader:
            row = Row(
                r["model"].strip(), r["part"].strip(), r["operation"].strip(),
                float(r["parts_min_inr"]), float(r["parts_max_inr"]),
                float(r["labour_min_inr"]), float(r["labour_max_inr"]),
                float(r["gst_pct"]), r["source_url"].strip(), r["source_status"].strip(),
            )
            out[(row.model, row.part, row.operation)] = row
        return out


def quote(model: str, part: str, operation: str, catalogue: dict | None = None) -> Quote:
    cat = catalogue if catalogue is not None else load_catalogue()
    main = cat.get((model, part, operation))
    if main is None:
        return Quote(0, 0, [], f"no catalogue price for {model} / {part} / {operation}")
    rows = [main]
    if operation in ("repair", "replace") and part in PAINTED_PARTS:
        paint = cat.get((model, part, "paint"))
        if paint is not None:
            rows.append(paint)
    lo = sum(r.total()[0] for r in rows)
    hi = sum(r.total()[1] for r in rows)
    note = "includes refinish" if len(rows) > 1 else ""
    return Quote(round(lo), round(hi), rows, note)


def total(quotes: list[Quote]) -> tuple[int, int]:
    return sum(q.min_inr for q in quotes), sum(q.max_inr for q in quotes)


def fmt_inr(v: float) -> str:
    """Indian digit grouping: 123456 -> 1,23,456."""
    n = int(round(v))
    s = str(abs(n))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        s = ",".join(groups + [tail])
    return ("-" if n < 0 else "") + "₹" + s
