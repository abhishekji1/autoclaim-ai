"""The staged Space folder must hold every file the app needs at import time."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_staged_space_imports(tmp_path):
    spec = importlib.util.spec_from_file_location("deploy_space", ROOT / "scripts" / "deploy_space.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.stage(tmp_path)
    assert (tmp_path / "data/price_catalogue.csv").read_bytes() == (ROOT / "space/public_fallback.csv").read_bytes()
    assert not list(tmp_path.rglob("*.sqlite3"))
    code = "import gradio_app, pathlib; assert pathlib.Path(gradio_app.TEMPLATE).exists(); print(len(gradio_app.pricing.MODELS))"
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=180,
                       env={"PYTHONPATH": str(tmp_path), "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", ""),
                            "GRADIO_ANALYTICS_ENABLED": "False", "PATH": __import__("os").environ.get("PATH", "")})
    assert r.returncode == 0, r.stderr[-2000:]
    assert int(r.stdout.strip().splitlines()[-1]) == len((ROOT / "data/vehicles.csv").read_text().splitlines()) - 1
