"""Build the Kaggle notebook + kernel-metadata.json from train_autoclaim.py.

Usage: python training/build_notebook.py [--smoke] [--out training/_kernel]
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent


def cells_from_percent(src: str):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        text = "\n".join(buf).strip("\n")
        if kind == "markdown":
            text = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in text.splitlines())
            cells.append({"cell_type": "markdown", "metadata": {}, "source": text})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text})

    for line in src.splitlines():
        if line.startswith("# %%"):
            flush()
            kind, buf = ("markdown" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    flush()
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(HERE / "_kernel"))
    ap.add_argument("--user", default="kabhishekk1")
    a = ap.parse_args()
    src = (HERE / "train_autoclaim.py").read_text(encoding="utf-8")
    if a.smoke:
        src = src.replace("SMOKE = False", "SMOKE = True", 1)
    nb = {"cells": cells_from_percent(src), "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "autoclaim_train.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    slug = "autoclaim-ai-train-smoke" if a.smoke else "autoclaim-ai-train"
    meta = {"id": f"{a.user}/{slug}", "title": slug, "code_file": "autoclaim_train.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": ["issamjebnouni/cardd", "humansintheloop/car-parts-and-car-damages"],
            "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("built", out, meta["id"])


if __name__ == "__main__":
    main()
