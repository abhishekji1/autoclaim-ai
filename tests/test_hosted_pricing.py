import csv
import hashlib
import sqlite3
from contextlib import closing

import pytest

from app import pricing as p


def test_catalogue_cache(monkeypatch):
    monkeypatch.delenv("AUTOCLAIM_LOCAL_ONLY", raising=False)
    for key, value in [("_cached", None), ("_revision", ""), ("_label", ""), ("_checked_at", -1000)]:
        monkeypatch.setattr(p, key, value)
    calls = []

    def remote(local):
        calls.append(1)
        if len(calls) != 2:
            raise TimeoutError
        return dict(local), "123abc"

    monkeypatch.setattr(p, "_remote", remote)
    assert p.catalogue_snapshot()[1] == "Local catalogue"
    monkeypatch.setattr(p, "_checked_at", -1000)
    rows, label = p.catalogue_snapshot()
    assert label.endswith("123abc")
    assert p.catalogue_snapshot()[0] is rows and len(calls) == 2
    monkeypatch.setattr(p, "_checked_at", -1000)
    assert p.catalogue_snapshot() == (rows, "Cached HF 123abc")
    monkeypatch.setenv("AUTOCLAIM_LOCAL_ONLY", "1")
    assert p.catalogue_snapshot()[1] == "Local catalogue"


def test_snapshot_integrity(tmp_path):
    target = tmp_path / "prices.sqlite3"
    with p.CATALOGUE.open(encoding="utf-8-sig") as f:
        row = next(csv.DictReader(f))
    with closing(sqlite3.connect(target)) as db:
        db.execute("PRAGMA user_version=1")
        db.execute("CREATE TABLE catalogue(" + ",".join(p.REQUIRED_COLUMNS) + ")")
        db.execute("INSERT INTO catalogue VALUES(?,?,?,?,?,?,?,?,?,?,?)", [row[c] for c in p.REQUIRED_COLUMNS])
        db.commit()
    manifest = dict(schema=1, rows=1, sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    assert len(p._snapshot(target, manifest, p._rows([row]))) == 1
    with pytest.raises(ValueError):
        p._snapshot(target, manifest, p.load_catalogue(p.CATALOGUE))
    for change in [dict(rows=2), dict(schema=2), dict(sha256="wrong")]:
        with pytest.raises(ValueError):
            p._snapshot(target, manifest | change, {})
    for invalid in [[row, row], [row | {"parts_min_inr": "nan"}], [row | {"gst_pct": "101"}]]:
        with pytest.raises(ValueError):
            p._rows(invalid)
