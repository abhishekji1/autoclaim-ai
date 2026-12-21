"""Polite, permission-gated price collector for the AutoClaim catalogue (standard library only).

It never fetches from a site unless:
  1. the site is in data/price_sources.json with "automated_access": true (set by a person who read the
     site's terms or holds written permission, with the evidence recorded), and
  2. the site's robots.txt allows the URL for this user agent.
It waits at least --delay seconds (default 5, or the site's Crawl-delay if larger) between requests, stops
after --max-pages, and reads only structured product data the site publishes for machines
(schema.org Product / Offer in JSON-LD): name, SKU / part number, brand, price, currency.

Commands
  check   URL ...                     show registry status and robots.txt decision, fetch nothing else
  collect --source NAME URL|@file ... fetch product pages and write data/collected/<name>_<date>.csv
  merge   COLLECTED.csv               add mapped rows to data/price_catalogue.csv (after a person fills in
                                      model, part and operation for each row and sets keep=yes)

The collected CSV keeps the page URL and fetch time for every price, so each catalogue row stays traceable.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import re
import sys
import time
import urllib.parse
import urllib.request
import urllib.robotparser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "data" / "price_sources.json"
OUT_DIR = ROOT / "data" / "collected"
CATALOGUE = ROOT / "data" / "price_catalogue.csv"
USER_AGENT = "AutoClaimPriceCollector/2.0 (indicative repair estimates; respects robots.txt)"
MIN_DELAY = 5.0
MAX_BYTES = 3_000_000
COLLECTED_COLUMNS = ["url", "fetched_at", "name", "sku", "mpn", "brand", "price", "currency",
                     "model", "part", "operation", "keep", "labour_min_inr", "labour_max_inr", "notes"]


class Refused(Exception):
    pass


def load_registry(path: Path = REGISTRY) -> dict[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {s["domain"].lower(): s for s in data["sources"]}


def source_for(url: str, registry: dict[str, dict]) -> dict | None:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    bare = host.removeprefix("www.")
    for dom, src in registry.items():  # the exact host or its www twin; other subdomains may have other terms
        if bare == dom.removeprefix("www."):
            return src
    return None


def robots_for(url: str, fetch=None) -> urllib.robotparser.RobotFileParser:
    parts = urllib.parse.urlparse(url)
    rp = urllib.robotparser.RobotFileParser()
    robots_url = f"{parts.scheme}://{parts.netloc}/robots.txt"
    try:
        text = (fetch or _fetch_text)(robots_url)
    except Exception:
        text = None
    if text is None:  # unreachable robots.txt: be conservative
        rp.parse(["User-agent: *", "Disallow: /"])
    else:
        rp.parse(text.splitlines())
    return rp


def permission(url: str, registry: dict[str, dict], fetch=None,
               robots_cache: dict | None = None) -> tuple[bool, str, float]:
    """(allowed, reason, delay seconds) for one URL. Checks the registry first, then robots.txt.
    robots_cache (host -> parser) keeps robots.txt to one request per host per run."""
    if urllib.parse.urlparse(url).scheme not in ("http", "https"):
        return False, "only http(s) URLs", 0.0
    src = source_for(url, registry)
    if src is None:
        return False, "site not in data/price_sources.json", 0.0
    if src.get("automated_access") is not True:
        state = "forbidden by its terms" if src.get("automated_access") is False else "not verified"
        return False, f"{src['name']}: automated access {state} ({src.get('evidence', '')[:140]})", 0.0
    host = urllib.parse.urlparse(url).netloc.lower()
    rp = robots_cache.get(host) if robots_cache is not None else None
    if rp is None:
        rp = robots_for(url, fetch)
        if robots_cache is not None:
            robots_cache[host] = rp
    if not rp.can_fetch(USER_AGENT, url):
        return False, "robots.txt disallows this URL", 0.0
    delay = max(MIN_DELAY, float(rp.crawl_delay(USER_AGENT) or 0))
    return True, f"{src['name']}: allowed (checked {src.get('checked_on', '?')})", delay


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect: the new URL has not been through the registry and robots.txt checks."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise Refused(f"redirect {code} to {newurl} refused (not permission-checked)")


_OPENER = urllib.request.build_opener(_NoRedirect)


class Polite:
    """Spaces every request to a host (robots.txt included) by that host's delay."""

    def __init__(self, floor: float = MIN_DELAY, clock=time.monotonic, sleep=time.sleep):
        self.floor, self.clock, self.sleep = max(MIN_DELAY, floor), clock, sleep
        self.last: dict[str, float] = {}
        self.delay: dict[str, float] = {}

    def fetch(self, url: str) -> str | None:
        host = urllib.parse.urlparse(url).netloc.lower()
        if host in self.last:
            wait = self.last[host] + self.delay.get(host, self.floor) - self.clock()
            if wait > 0:
                self.sleep(wait)
        try:
            return _fetch_text(url)
        finally:
            self.last[host] = self.clock()


def _fetch_text(url: str) -> str | None:
    if urllib.parse.urlparse(url).scheme not in ("http", "https"):
        raise Refused("only http(s) URLs")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html,text/plain"})
    with _OPENER.open(req, timeout=20) as r:  # redirects refused by _NoRedirect
        if r.status != 200:
            return None
        raw = r.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("page too large")
        return raw.decode(r.headers.get_content_charset() or "utf-8", "replace")


LD_RE = re.compile(r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', re.S | re.I)


def _walk(node):
    if isinstance(node, list):
        for n in node:
            yield from _walk(n)
    elif isinstance(node, dict):
        yield node
        for k in ("@graph", "itemListElement", "item", "mainEntity"):
            if k in node:
                yield from _walk(node[k])


def _types(node: dict) -> set[str]:
    t = node.get("@type", [])
    return {x.lower() for x in (t if isinstance(t, list) else [t]) if isinstance(x, str)}


def extract_products(html_text: str) -> list[dict]:
    """schema.org Product + Offer records from JSON-LD blocks. Nothing else on the page is read."""
    out = []
    for block in LD_RE.findall(html_text):
        try:
            data = json.loads(block.strip())
        except json.JSONDecodeError:
            continue
        for node in _walk(data):
            if "product" not in _types(node):
                continue
            offers = node.get("offers") or {}
            offers = offers if isinstance(offers, list) else [offers]
            for off in offers:
                if not isinstance(off, dict):
                    continue
                price = off.get("price", off.get("lowPrice"))
                try:
                    price = float(str(price).replace(",", ""))
                except (TypeError, ValueError):
                    continue
                brand = node.get("brand")
                brand = brand.get("name", "") if isinstance(brand, dict) else (brand or "")
                out.append({"name": str(node.get("name", ""))[:200], "sku": str(node.get("sku", ""))[:60],
                            "mpn": str(node.get("mpn", ""))[:60], "brand": str(brand)[:60], "price": price,
                            "currency": str(off.get("priceCurrency", ""))[:5]})
    return out


def cmd_check(urls: list[str]) -> int:
    reg = load_registry()
    for u in urls:
        ok, why, delay = permission(u, reg)
        print(f"{'ALLOWED ' if ok else 'REFUSED '} {u}\n         {why}" + (f" (delay {delay:.0f}s)" if ok else ""))
    return 0


def _read_urls(items: list[str]) -> list[str]:
    urls = []
    for it in items:
        if it.startswith("@"):
            urls += [ln.strip() for ln in Path(it[1:]).read_text(encoding="utf-8").splitlines()
                     if ln.strip() and not ln.startswith("#")]
        else:
            urls.append(it)
    return urls


def cmd_collect(source: str, items: list[str], max_pages: int, delay_floor: float) -> int:
    reg = load_registry()
    src = next((s for s in reg.values() if s["name"] == source), None)
    if src is None:
        print(f"unknown source '{source}'; add it to {REGISTRY.name} first")
        return 2
    urls = _read_urls(items)[:max_pages]
    rows, refused = [], 0
    polite, robots_cache = Polite(delay_floor), {}
    for u in urls:
        if source_for(u, reg) is not src:
            print(f"REFUSED {u}: not on {src['domain']}")
            refused += 1
            continue
        ok, why, delay = permission(u, reg, fetch=polite.fetch, robots_cache=robots_cache)
        if not ok:
            print(f"REFUSED {u}: {why}")
            refused += 1
            continue
        host = urllib.parse.urlparse(u).netloc.lower()
        polite.delay[host] = max(delay, polite.floor)
        try:
            page = polite.fetch(u)
        except Exception as exc:
            print(f"FAILED  {u}: {type(exc).__name__}")
            continue
        found = extract_products(page or "")
        now = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        for p in found:
            rows.append({"url": u, "fetched_at": now, **p, "model": "", "part": "", "operation": "", "keep": "",
                         "labour_min_inr": "", "labour_max_inr": "", "notes": ""})
        print(f"OK      {u}: {len(found)} product price(s)")
    if not rows:
        print(f"nothing collected ({refused} refused)")
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{source}_{dt.date.today():%Y%m%d}.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLLECTED_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} row(s) to {out}. Fill in model, part, operation and keep=yes, then run merge.")
    return 0


def cmd_merge(path: Path, gst_pct: float = 18.0) -> int:
    sys.path.insert(0, str(ROOT))
    from app import pricing
    from app.parts import PARTS

    with open(path, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("keep", "").strip().lower() == "yes"]
    with open(CATALOGUE, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        cat = list(reader)
    keys = {(r["model"], r["part"], r["operation"]): i for i, r in enumerate(cat)}
    reg = load_registry()
    added = replaced = 0
    for r in rows:
        src = source_for(r.get("url", ""), reg)
        if src is None or src.get("automated_access") is not True:
            print(f"skip {r.get('url')}: its site is not permitted in {REGISTRY.name}")
            continue
        try:
            incl = float(r["price"])
        except (TypeError, ValueError):
            incl = float("nan")
        if not (math.isfinite(incl) and 0 < incl <= 10_000_000):
            print(f"skip {r['url']}: price {r.get('price')!r} is not a valid amount")
            continue
        model, part, op = r["model"].strip(), r["part"].strip(), r["operation"].strip()
        if model not in pricing.MODELS or part not in PARTS or op not in pricing.OPERATIONS:
            print(f"skip {r['url']}: model/part/operation not valid ({model}, {part}, {op})")
            continue
        if r.get("currency", "INR").upper() not in ("", "INR"):
            print(f"skip {r['url']}: currency {r['currency']}")
            continue
        ex_gst = round(incl / (1 + gst_pct / 100))  # MRPs in India include GST
        k = (model, part, op)
        old = cat[keys[k]] if k in keys else {}
        lab_min = (r.get("labour_min_inr") or "").strip() or old.get("labour_min_inr", "")
        lab_max = (r.get("labour_max_inr") or "").strip() or old.get("labour_max_inr", "")
        if lab_min == "" or lab_max == "":
            print(f"skip {r['url']}: no labour figures given and no existing catalogue row to keep them from")
            continue
        new = {"model": model, "part": part, "operation": op, "parts_min_inr": ex_gst, "parts_max_inr": ex_gst,
               "labour_min_inr": lab_min, "labour_max_inr": lab_max,
               "gst_pct": gst_pct, "source_url": r["url"], "source_status": "sourced",
               "notes": f"collected {r['fetched_at']}: {r['name']} {r.get('mpn') or r.get('sku')} MRP {incl:.0f} "
                        f"incl. GST -> ex-GST; labour {'given' if r.get('labour_min_inr') else 'kept from the previous row'}"
                        + (f"; {r['notes']}" if r.get("notes") else "")}
        if k in keys:
            cat[keys[k]] = new
            replaced += 1
        else:
            keys[k] = len(cat)
            cat.append(new)
            added += 1
    with open(CATALOGUE, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(cat)
    print(f"catalogue: {added} added, {replaced} replaced from {len(rows)} kept row(s)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("urls", nargs="+")
    c = sub.add_parser("collect")
    c.add_argument("--source", required=True)
    c.add_argument("--max-pages", type=int, default=200)
    c.add_argument("--delay", type=float, default=MIN_DELAY)
    c.add_argument("urls", nargs="+", help="URLs or @file with one URL per line")
    c = sub.add_parser("merge")
    c.add_argument("path", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "check":
        return cmd_check(a.urls)
    if a.cmd == "collect":
        return cmd_collect(a.source, a.urls, a.max_pages, max(MIN_DELAY, a.delay))
    return cmd_merge(a.path)


if __name__ == "__main__":
    sys.exit(main())
