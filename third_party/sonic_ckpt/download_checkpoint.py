#!/usr/bin/env python3
"""Download the SONIC WBC-teacher checkpoint from Hugging Face.

The weights (``sonic_release/last.pt``, ~448 MB) are NOT committed to this repo
(too large for our git-LFS budget). Run this once to fetch them locally; the
SONIC teacher (``src/wbc_mjlab/rl/sonic_teacher.py``) loads them from
``third_party/sonic_ckpt/sonic_release/``.

    python third_party/sonic_ckpt/download_checkpoint.py

Requires ``huggingface_hub`` (in the ``sonic`` optional-dependency group):
    uv sync --extra sonic        # or: uv pip install huggingface_hub

Source: HF ``nvidia/GEAR-SONIC``, path ``sonic_release/`` (NVIDIA Open Model
License — see ../GR00T-WholeBodyControl/LICENSE and ./README.md).
"""

import os

REPO_ID = "nvidia/GEAR-SONIC"
FILES = ["sonic_release/last.pt", "sonic_release/config.yaml"]
DEST = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
  try:
    from huggingface_hub import hf_hub_download
  except ImportError:
    raise SystemExit(
      "huggingface_hub not installed. Run `uv sync --extra sonic` "
      "(or `uv pip install huggingface_hub`) first."
    )
  for fname in FILES:
    print(f"Downloading {REPO_ID}:{fname} ...")
    path = hf_hub_download(repo_id=REPO_ID, filename=fname, local_dir=DEST)
    size_mb = os.path.getsize(path) / 1e6
    print(f"  -> {path}  ({size_mb:.1f} MB)")
  print("Done. SONIC checkpoint ready under sonic_release/.")


if __name__ == "__main__":
  main()
