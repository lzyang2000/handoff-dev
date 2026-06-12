# SONIC checkpoint

The **GEAR-SONIC** whole-body-control policy released by NVIDIA, used as the
HANDOFF WBC distillation teacher (see `src/wbc_mjlab/rl/sonic_teacher.py`).

`sonic_release/last.pt` (~448 MB) is **not committed** (too large for our
git-LFS budget) and is gitignored. `sonic_release/config.yaml` (small, the
authoritative actor/obs spec) **is** committed.

## Get the weights

```bash
python third_party/sonic_ckpt/download_checkpoint.py
```

(requires `huggingface_hub` — `uv sync --extra sonic`). This fetches
`sonic_release/last.pt` + `config.yaml` into `sonic_release/`. Equivalent:
`third_party/GR00T-WholeBodyControl/download_from_hf.py --training --no-smpl`.

## Provenance / license

- Source: Hugging Face `nvidia/GEAR-SONIC`, path `sonic_release/`.
- Model class / code: `third_party/GR00T-WholeBodyControl` submodule (`gear_sonic`).
- **License: NVIDIA Open Model License** (commercial use permitted with
  attribution; comply with NVIDIA's Trustworthy AI terms). Repo code is
  Apache-2.0. See `third_party/GR00T-WholeBodyControl/LICENSE`.
