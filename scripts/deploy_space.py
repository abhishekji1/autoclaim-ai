"""Deploy AutoClaim AI to its Hugging Face Space (Gradio SDK, CPU).

  python scripts/deploy_space.py --space abhishek-1-gglacc/autoclaim-ai --wait
  python scripts/deploy_space.py --space ... --set-hf-token-from "<keys.env>" --hf-token-key HUGGINGFACE_FULL_ACCESS_API_KEY

Auth: HF_TOKEN env var (CI) or the cached `hf auth login` token. Only an explicit allow-list is uploaded,
so .env, .venv, .git, datasets and weights never leave the machine. The Space reads the model weights from
the private model repo with its own HF_TOKEN secret. Unrelated remote files are preserved.
Facts (2026-12): free accounts get 402 creating Gradio Spaces on cpu-basic; this Space keeps cpu-basic
from before that rule, so the script never re-creates or re-requests hardware.
"""
from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import time
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = ["app/*.py", "data/vehicles.csv", "data/segments.csv",
           "data/price_list_template.csv", "gradio_app.py", "requirements.txt", "packages.txt"]


def stage(dst: Path) -> None:
    for pattern in INCLUDE:
        for src in ROOT.glob(pattern):
            out = dst / src.relative_to(ROOT)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out)
    # The public bundle contains only the pre-existing public anchor prices.
    shutil.copy2(ROOT / "space" / "public_fallback.csv", dst / "data" / "price_catalogue.csv")
    shutil.copy2(ROOT / "space" / "README.md", dst / "README.md")
    (dst / "LICENSE").write_text((ROOT / "LICENSE").read_text(encoding="utf-8"), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", default=os.getenv("HF_SPACE"), required=os.getenv("HF_SPACE") is None)
    ap.add_argument("--set-hf-token-from", help="dotenv file; copies one key into the Space secret HF_TOKEN")
    ap.add_argument("--hf-token-key", default="HUGGINGFACE_FULL_ACCESS_API_KEY")
    ap.add_argument("--wait", action="store_true")
    args = ap.parse_args()
    api = HfApi(token=os.getenv("HF_TOKEN") or None)
    if not api.repo_exists(args.space, repo_type="space"):
        raise SystemExit(f"Space {args.space} does not exist; create it first (see docs/DEPLOY.md)")

    if args.set_hf_token_from:
        from dotenv import dotenv_values

        value = dotenv_values(args.set_hf_token_from.strip().strip('"')).get(args.hf_token_key)
        if not value:
            raise SystemExit(f"{args.hf_token_key} not found")
        api.add_space_secret(args.space, "HF_TOKEN", value)
        print("Space secret set: HF_TOKEN")

    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp))
        head = api.space_info(args.space).sha
        commit = api.upload_folder(parent_commit=head,
            repo_id=args.space, repo_type="space", folder_path=tmp, delete_patterns=None,
            commit_message=os.getenv("DEPLOY_MESSAGE", "Deploy"),
        )
    print("Uploaded:", getattr(commit, "commit_url", commit))
    if args.wait:
        time.sleep(15)
        last = None
        for _ in range(90):
            rt = api.get_space_runtime(args.space)
            if rt.stage != last:
                print(f"stage={rt.stage} hardware={rt.hardware}", flush=True)
                last = rt.stage
            if rt.stage in ("RUNNING", "RUNTIME_ERROR", "BUILD_ERROR", "CONFIG_ERROR", "NO_APP_FILE"):
                if rt.raw.get("errorMessage"):
                    print("error:", rt.raw["errorMessage"][:3000])
                raise SystemExit(0 if rt.stage == "RUNNING" else 1)
            time.sleep(10)
        raise SystemExit("Timed out waiting for the Space")


if __name__ == "__main__":
    main()
