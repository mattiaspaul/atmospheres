# Copyright (C) 2026 Mattias Heinrich (University of Luebeck)
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VAR3D-Commercial
#
# This file is part of VAR3D and is dual-licensed: you may use it under the terms of the GNU Affero General
# Public License v3.0 (see LICENSE) or under a separate commercial licence (see LICENSE-COMMERCIAL.md).

"""
Sample volumes from a trained VAR3D snapshot (scripts/train_var3d.py) and save them as NIfTI.
  paper setting (top-k 600, top-p 0.95, autoguidance with the 10k-step snapshot, w = 2):
  python scripts/sample.py --ckpt runs/var3d/model_020000.pt --guide runs/var3d/model_010000.pt --n 8 \
      --out runs/var3d/samples
  decode the same tokens with a second (e.g. widened) decoder: --tok2 runs/tokenizer_widedec/best.pt --out2 <dir>
Volumes on the generator grid (D, H, W) = (64, 256, 256) at (2, 1, 1) mm, mapped back to HU ([-150, 350] window).
Array axes (d, h, w) -> world (+z, -y, -x) as in ct3d.VolumeSampler, so the NIfTI affine is diag(-1, -1, 2) (RAS).
Optionally (--n-real > 0, needs the packed data) also writes TCIA validation volumes and their reconstructions.
"""
import argparse
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from var3d.ct3d import COND3D_NAMES, HU_MAX, HU_MIN, SPACING  # noqa: E402
from var3d.tokenizer3d import load_tokenizer3d  # noqa: E402
from var3d.var3d import VAR3D, GenConfig3D  # noqa: E402


def save(vol, path):
    """vol: [D, H, W] in [0, 1] -> int16 HU NIfTI."""
    hu = (vol.float().clamp(0, 1) * (HU_MAX - HU_MIN) + HU_MIN).round().short().cpu().numpy()
    aff = np.diag([-SPACING[2], -SPACING[1], SPACING[0], 1.0])
    nib.save(nib.Nifti1Image(np.ascontiguousarray(hu.transpose(2, 1, 0)), aff), str(path))


def load_var3d(path):
    ck = torch.load(path, map_location="cuda", weights_only=False)
    cfg = dict(ck["config"]); cfg["scales"] = tuple(tuple(s) for s in cfg["scales"])
    model = VAR3D(GenConfig3D(**cfg)).cuda().eval()
    model.load_state_dict(ck["model"])
    return model, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="VAR3D snapshot (model_<step>.pt or last.pt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tok", default="", help="tokeniser checkpoint (default: the one stored in --ckpt)")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--n-real", type=int, default=0, help="also export this many TCIA val volumes + reconstructions")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=600)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--guide", default="", help="weaker snapshot of the same model for autoguidance (paper: 10k steps)")
    ap.add_argument("--w", type=float, default=2.0, help="autoguidance weight (1 = off; only used with --guide)")
    ap.add_argument("--tok2", default="", help="second tokeniser (same codes): decode the same tokens again into --out2")
    ap.add_argument("--out2", default="")
    ap.add_argument("--cond", default="", help="sampling condition, e.g. dom_msd=1,zoom=1 (COND3D_NAMES, normalised; "
                    "default all 0 = centred TCIA)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model, ck = load_var3d(a.ckpt)
    tok = load_tokenizer3d(a.tok or ck["tok"]).eval()
    tok2 = load_tokenizer3d(a.tok2).eval() if a.tok2 else None
    if tok2 is not None:
        Path(a.out2).mkdir(parents=True, exist_ok=True)
    guide = None
    if a.guide:
        guide, gk = load_var3d(a.guide)
        print(f"autoguidance: guide {a.guide} (step {gk['step']}), w {a.w}")
    g = torch.Generator(device="cuda").manual_seed(a.seed)
    cvec = None
    if a.cond:
        cvec = torch.zeros(len(COND3D_NAMES), device="cuda")
        for kv in a.cond.split(","):
            nm, val = kv.split("="); cvec[COND3D_NAMES.index(nm)] = float(val)
        print("cond", dict(zip(COND3D_NAMES, cvec.tolist())))
    k = 0
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        while k < a.n:
            n = min(a.bs, a.n - k)
            t0 = time.time()
            idxs = model.generate(tok, n, temperature=a.temperature, top_k=a.top_k, top_p=a.top_p, generator=g,
                                  guide=guide, w=a.w, cond=None if cvec is None else cvec[None].expand(n, -1))
            vol = tok.decode_idx(idxs)[:, 0]
            vol2 = tok2.decode_idx(idxs)[:, 0] if tok2 is not None else [None] * n
            for v, v2 in zip(vol, vol2):
                save(v, out / f"sample_{k:02d}.nii.gz")
                if v2 is not None:
                    save(v2, Path(a.out2) / f"sample_{k:02d}.nii.gz")
                k += 1
            print(f"{k}/{a.n} | {(time.time() - t0) / n:.2f} s/volume (sample + decode)", flush=True)
        if a.n_real > 0:
            from var3d.ct3d import val_volumes
            real = val_volumes()[:a.n_real]
            rec = tok.decode_idx(tok.encode_idx(real))[:, 0]
            for i in range(len(real)):
                save(real[i, 0], out / f"real_val{i:02d}.nii.gz")
                save(rec[i], out / f"recon_val{i:02d}.nii.gz")
    print(f"step {ck['step']} -> {out}")


if __name__ == "__main__":
    main()
