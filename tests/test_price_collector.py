"""Offline tests for scripts/price_collector.py: the permission gate and the JSON-LD extractor."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import price_collector as pc  # noqa: E402

REG = {
    "allowed.example": {"name": "ok", "domain": "allowed.example", "automated_access": True, "checked_on": "2026-12-21"},
    "nope.example": {"name": "nope", "domain": "nope.example", "automated_access": False, "evidence": "terms forbid"},
    "unknown.example": {"name": "unk", "domain": "unknown.example", "automated_access": None, "evidence": "?"},
}


def robots(text):
    return lambda url: text


def test_permission_gate():
    open_robots = robots("User-agent: *\nAllow: /\nCrawl-delay: 9")
    ok, why, delay = pc.permission("https://allowed.example/p/1", REG, open_robots)
    assert ok and delay == 9
    assert not pc.permission("https://nope.example/p", REG, open_robots)[0]
    assert "not verified" in pc.permission("https://unknown.example/p", REG, open_robots)[1]
    assert "not in data" in pc.permission("https://other.example/p", REG, open_robots)[1]
    assert not pc.permission("ftp://allowed.example/p", REG, open_robots)[0]
    closed = robots("User-agent: *\nDisallow: /parts/")
    assert pc.permission("https://allowed.example/parts/1", REG, closed)[1] == "robots.txt disallows this URL"
    assert pc.permission("https://allowed.example/other", REG, closed)[2] == pc.MIN_DELAY  # floor applies


def test_unreachable_robots_means_no():
    def boom(url):
        raise OSError("down")
    assert not pc.permission("https://allowed.example/p", REG, boom)[0]


def test_real_registry_blocks_sites_whose_terms_forbid_it():
    reg = pc.load_registry()
    for dom in ("www.marutisuzuki.com", "gomechanic.in", "www.ridenrepair.com"):
        assert reg[dom]["automated_access"] is False
    assert not any(s["automated_access"] is True for s in reg.values())  # nothing enabled by default


def test_extract_products_jsonld_only():
    page = """<html><script type="application/ld+json">{"@context":"https://schema.org","@graph":[
      {"@type":"Product","name":"Bumper Front","mpn":"71711M75T00","brand":{"@type":"Brand","name":"Maruti"},
       "offers":{"@type":"Offer","price":"2,200.00","priceCurrency":"INR"}},
      {"@type":"BreadcrumbList"}]}</script>
      <script type="application/ld+json">not json</script><p>Price: Rs 9999</p></html>"""
    out = pc.extract_products(page)
    assert out == [{"name": "Bumper Front", "sku": "", "mpn": "71711M75T00", "brand": "Maruti",
                    "price": 2200.0, "currency": "INR"}]
    assert pc.extract_products("<p>Rs 500</p>") == []


def test_redirects_are_refused():
    import http.server
    import threading

    import pytest

    hits = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            if self.path == "/p":
                self.send_response(302)
                self.send_header("Location", "/private/x")
                self.end_headers()
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"secret")

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with pytest.raises(pc.Refused):
            pc._fetch_text(f"http://127.0.0.1:{srv.server_port}/p")
        assert hits == ["/p"]  # the redirect target was never requested
    finally:
        srv.shutdown()


def test_polite_spaces_requests_per_host_including_robots(monkeypatch):
    t = [0.0]
    slept = []
    monkeypatch.setattr(pc, "_fetch_text", lambda url: "User-agent: *\nAllow: /\nCrawl-delay: 7")
    polite = pc.Polite(5, clock=lambda: t[0], sleep=lambda s: (slept.append(s), t.__setitem__(0, t[0] + s)))
    cache = {}
    ok, _, delay = pc.permission("https://allowed.example/a", REG, polite.fetch, cache)  # robots.txt: 1st request
    assert ok and delay == 7 and slept == []
    polite.delay["allowed.example"] = delay
    polite.fetch("https://allowed.example/a")  # page right after robots.txt must wait
    assert slept == [7]
    pc.permission("https://allowed.example/b", REG, polite.fetch, cache)  # cached: no new robots request
    assert slept == [7]
    polite.fetch("https://other.example/x")  # another host does not wait
    assert slept == [7]


def test_subdomains_do_not_inherit_permission():
    assert pc.source_for("https://allowed.example/p", REG) is REG["allowed.example"]
    assert pc.source_for("https://www.allowed.example/p", REG) is REG["allowed.example"]
    assert pc.source_for("https://shop.allowed.example/p", REG) is None
