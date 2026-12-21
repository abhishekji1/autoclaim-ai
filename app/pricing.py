"""Indicative INR pricing. Not validated; every number is a range.

Where a price comes from, in order of preference:
  1. a price list the user uploads for this session (a dealer's or insurer's own rates), else
  2. a checked private HF snapshot with a local CSV fallback, else
  3. a segment estimate: models in data/vehicles.csv without their own rows take the range spanned by the
     catalogue models of the same segment (data/segments.csv), widened by 10 % on each side.

Item range = (parts + labour) x (1 + GST). For painted body panels, `repair` and `replace` also include the
panel's `paint` row, because a dent repair or a new panel is refinished before handover.
The estimate total is the sum of item minimums and the sum of item maximums.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
CATALOGUE = DATA / "price_catalogue.csv"
CATALOGUE_MODELS = ["Swift", "Baleno", "i20", "Nexon", "XUV700"]
SEGMENT_WIDEN = 0.10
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
    segment_labour: bool = False

    def total(self) -> tuple[float, float]:
        g = 1 + self.gst_pct / 100
        return (self.parts_min + self.labour_min) * g, (self.parts_max + self.labour_max) * g


@dataclass
class Quote:
    min_inr: int
    max_inr: int
    rows: list[Row]
    note: str = ""
    basis: str = ""  # sourced | assumption | segment estimate | your price list | "" (unpriced)

    @property
    def priced(self) -> bool:
        return bool(self.rows) or self.basis == "your price list"

    @property
    def sourced(self) -> bool:
        return bool(self.rows) and all(r.source_status == "sourced" and not r.segment_labour for r in self.rows)


@dataclass(frozen=True)
class Vehicle:
    make: str
    model: str
    segment: str
    price_source: str  # catalogue | segment

    @property
    def label(self) -> str:
        return f"{self.make} {self.model}"


@lru_cache(maxsize=1)
def vehicles() -> dict[str, Vehicle]:
    with open(DATA / "vehicles.csv", encoding="utf-8", newline="") as f:
        out = {}
        for r in csv.DictReader(f):
            v = Vehicle(r["make"].strip(), r["model"].strip(), r["segment"].strip(), r["price_source"].strip())
            out[v.model] = v
        return out


@lru_cache(maxsize=1)
def segments() -> dict[str, dict]:
    with open(DATA / "segments.csv", encoding="utf-8", newline="") as f:
        return {r["segment"]: {"label": r["label"], "anchors": [a for a in r["anchors"].split(";") if a],
                               "notes": r["notes"]} for r in csv.DictReader(f)}


MODELS = list(vehicles())
MAKES = sorted({v.make for v in vehicles().values()})


def models_of(make: str) -> list[str]:
    return [m for m, v in vehicles().items() if v.make == make]


REPO = "abhishek-1-gglacc/autopartsindia"
_lock = threading.Lock()
_checked_at = float("-inf")
_cached = None
_revision = ""
_label = "Local catalogue"


def _rows(records):
    result = {}
    for r in records:
        key = tuple(r[c].strip() for c in REQUIRED_COLUMNS[:3])
        values = tuple(float(r[c]) for c in REQUIRED_COLUMNS[3:8])
        lo, hi, labour_lo, labour_hi, tax = values
        if (key in result or not all(key) or not all(math.isfinite(x) for x in values)
                or not 0 <= lo <= hi <= 10000000 or not 0 <= labour_lo <= labour_hi <= 10000000
                or not 0 <= tax <= 100):
            raise ValueError(f"Invalid price row {key}")
        result[key] = Row(*key, *values, r["source_url"].strip(), r["source_status"].strip(),
                          "Segment labour estimate" in r["notes"])
    return result


@lru_cache(maxsize=4)
def _read_catalogue(p: Path, mtime_ns: int, size: int, inode: int):
    with p.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"price catalogue missing columns: {missing}")
        return _rows(reader)


def _snapshot(path, meta, local):
    if (meta["schema"] != 1 or path.stat().st_size > 16000000
            or hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]):
        raise ValueError("Invalid price snapshot")
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        if db.execute("PRAGMA user_version").fetchone() != (1,) or db.execute("PRAGMA quick_check").fetchone()!=("ok",):
            raise ValueError("Invalid catalogue schema or integrity")
        db.row_factory = sqlite3.Row
        result = _rows(db.execute("SELECT " + ",".join(REQUIRED_COLUMNS) + " FROM catalogue"))
    if not result or len(result) != meta["rows"] or not local.keys() <= result.keys():
        raise ValueError("Incomplete price snapshot")
    valid_parts={k[1] for k in local}
    for (model,part,op),row in result.items():
        if (model not in vehicles() or part not in valid_parts or op not in OPERATIONS
                or row.source_status not in {"assumption","sourced"}):
            raise ValueError("Unknown price mapping")
    return result


def _remote(local):
    from huggingface_hub import HfApi, get_token, hf_hub_download

    token = os.getenv("AUTOCLAIM_PRICE_TOKEN") or get_token()
    if not token:
        raise RuntimeError("No price access")
    info = HfApi(token=token).dataset_info(REPO, timeout=6)
    if not info.private or not info.sha:
        raise ValueError("Expected private price dataset")
    if _cached is not None and _revision == info.sha:
        return _cached, info.sha
    def download(name):
        return Path(hf_hub_download(REPO,name,repo_type="dataset",revision=info.sha,token=token,etag_timeout=6))
    meta = json.loads(download("manifest.json").read_text(encoding="utf8"))
    return _snapshot(download("prices.sqlite3"),meta,local),info.sha


def catalogue_snapshot():
    """Check the Hub at most once per 15 minutes per backend process."""
    global _cached, _checked_at, _revision, _label
    stamp = CATALOGUE.stat()
    local = _read_catalogue(CATALOGUE, stamp.st_mtime_ns, stamp.st_size, stamp.st_ino)
    if os.getenv("AUTOCLAIM_LOCAL_ONLY") == "1":
        return local, "Local catalogue"
    with _lock:
        if time.monotonic() - _checked_at >= 900:
            try:
                _cached, _revision = _remote(local)
                _label = "AutoParts India / HF " + _revision[:12]
            except Exception as exc:  # A provider outage must never block offline estimates.
                logging.getLogger(__name__).warning("Price sync unavailable (%s)", type(exc).__name__)
                _label = "Cached HF " + _revision[:12] if _cached else "Local catalogue"
            _checked_at = time.monotonic()
        return _cached or local, _label


def load_catalogue(path: str | None = None) -> dict[tuple[str, str, str], Row]:
    if path is None:
        return catalogue_snapshot()[0]
    p = Path(path)
    stamp = p.stat()
    return _read_catalogue(p, stamp.st_mtime_ns, stamp.st_size, stamp.st_ino)


def quote(model: str, part: str, operation: str, catalogue: dict | None = None,
          price_list: dict | None = None) -> Quote:
    if price_list and (part, operation) in price_list:
        lo, hi, note = price_list[(part, operation)]
        return Quote(int(lo), int(hi), [], note, "your price list")
    cat = catalogue if catalogue is not None else load_catalogue()
    veh = vehicles().get(model)
    if veh is not None and veh.price_source == "segment" and (model, part, operation) not in cat:
        return _segment_quote(veh, part, operation, cat)  # own rows (e.g. collected later) win when present
    return _catalogue_quote(model, part, operation, cat)


def _segment_quote(veh: Vehicle, part: str, operation: str, cat: dict) -> Quote:
    seg = segments().get(veh.segment)
    anchors = seg["anchors"] if seg else []
    qs = [q for q in (_catalogue_quote(a, part, operation, cat) for a in anchors) if q.priced]
    if not qs:
        return Quote(0, 0, [], f"no catalogue price for {veh.segment} / {part} / {operation}")
    lo = min(q.min_inr for q in qs) * (1 - SEGMENT_WIDEN)
    hi = max(q.max_inr for q in qs) * (1 + SEGMENT_WIDEN)
    rows = [r for q in qs for r in q.rows]
    note = f"{seg['label']} estimate from {' & '.join(anchors)}"
    return Quote(round(lo), round(hi), rows, note, "segment estimate")


def _catalogue_quote(model: str, part: str, operation: str, cat: dict) -> Quote:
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
    if main.segment_labour:
        note = "estimated fitting and refinish" if len(rows) > 1 else "estimated fitting"
    basis = "sourced" if all(r.source_status == "sourced" and not r.segment_labour for r in rows) else "assumption"
    return Quote(round(lo), round(hi), rows, note, basis)


PRICE_LIST_MAX_ROWS = 500
PRICE_LIST_MAX_INR = 10_000_000


def parse_price_list(text: str, valid_parts: set[str]) -> tuple[dict, list[str]]:
    """Parse a user's price list CSV (part, operation, min_inr, max_inr[, notes]); amounts include GST.

    Returns ({(part, operation): (min, max, note)}, problems). Bad rows are skipped and reported.
    """
    out: dict = {}
    problems: list[str] = []
    reader = csv.DictReader(io.StringIO(text, newline=""))
    need = {"part", "operation", "min_inr", "max_inr"}
    try:
        cols = {c.strip().lower() for c in (reader.fieldnames or [])}
    except csv.Error:
        return {}, ["the file is not a valid CSV"]
    if not need <= cols:
        return {}, [f"price list needs the columns {sorted(need)}; found {sorted(cols)[:10]}"]
    i = 1
    try:
        for i, raw in enumerate(reader, start=2):
            if i - 1 > PRICE_LIST_MAX_ROWS:
                problems.append(f"only the first {PRICE_LIST_MAX_ROWS} rows were read")
                break
            # extra fields land under the key None as a list: ignore them
            r = {k.strip().lower(): (v or "").strip() for k, v in raw.items() if isinstance(k, str)
                 and (v is None or isinstance(v, str))}
            if any(len(v) > 500 for v in r.values()):
                problems.append(f"row {i}: a field is longer than 500 characters")
                continue
            part, op = r.get("part", "").lower(), r.get("operation", "").lower()
            if part not in valid_parts:
                problems.append(f"row {i}: unknown part '{r.get('part', '')[:40]}'")
                continue
            if op not in OPERATIONS:
                problems.append(f"row {i}: operation must be one of {OPERATIONS}")
                continue
            try:
                lo = float(r.get("min_inr", "").replace(",", ""))
                hi = float(r.get("max_inr", "").replace(",", ""))
            except ValueError:
                problems.append(f"row {i}: min_inr and max_inr must be numbers")
                continue
            if not (0 <= lo <= hi <= PRICE_LIST_MAX_INR):
                problems.append(f"row {i}: need 0 <= min_inr <= max_inr <= {PRICE_LIST_MAX_INR}")
                continue
            note = re.sub("[\x00-\x1f\x7f\ud800-\udfff\ufffe\uffff]", " ", r.get("notes", ""))[:120]
            out[(part, op)] = (round(lo), round(hi), note)
    except csv.Error:
        problems.append(f"row {i + 1}: not valid CSV (for example a field that is far too long); reading stopped")
    return out, problems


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
