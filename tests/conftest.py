import tempfile

import pytest


@pytest.fixture(autouse=True)
def _private_tempdir(tmp_path, monkeypatch):
    """Reports made by tests (with test customer details) go to the test's own temp folder, not %TEMP%."""
    d = tmp_path / "tmp"
    d.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(d))
