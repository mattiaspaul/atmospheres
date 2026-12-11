# Copyright (C) 2026 Mattias Heinrich (University of Luebeck)
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VAR3D-Commercial
#
# This file is part of VAR3D and is dual-licensed: you may use it under the terms of the GNU Affero General
# Public License v3.0 (see LICENSE) or under a separate commercial licence (see LICENSE-COMMERCIAL.md).

"""
Encode a pool of online 3D-affine augmented CT volumes (var3d/ct3d.py) with a trained tokeniser, together with their
augmentation / domain conditioning vectors (COND3D_NAMES), for training VAR3D (scripts/train_var3d.py).
  python scripts/encode_tokens.py --tok runs/tokenizer/best.pt --n 16000 --out runs/tokenizer/pool.pt
The paper pool: 16k volumes (about a quarter without augmentation, Aug3D.p_identity = 0.25), < 1 GB on disk.
Validation = the 16 TCIA validation volumes, centred identity crops, cond = 0 (TCIA domain).
Tokens are stored as int16 per scale ([N, z, y, x]); cond as fp16.
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from var3d.ct3d import COND3D_DIM, COND3D_NAMES, GRID, VolumeStream, val_volumes  # noqa: E402
from var3d.tokenizer3d import load_tokenizer3d  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=16000)
    ap.add_argument("--shares", default="tcia:0.35,msd:0.3,msdts:0.2,amos:0.15")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    tok = load_tokenizer3d(a.tok)
    shares = {k: float(v) for k, v in (p.split(":") for p in a.shares.split(","))}
    stream = VolumeStream(shares, a.bs, patch=GRID, workers=a.workers)
    toks, conds, t0 = [[] for _ in tok.scales], [], time.time()
    for i in range(a.n // a.bs):
        x, c = stream.next()
        with torch.autocast("cuda", torch.bfloat16):
            for store, idx in zip(toks, tok.encode_idx(x)):
                store.append(idx.to(torch.int16).cpu())
        conds.append(c.half().cpu())
        if (i + 1) % 100 == 0:
            el = time.time() - t0
            print(f"{(i + 1) * a.bs} / {a.n} volumes, {el / (i + 1) / a.bs:.3f} s/volume", flush=True)
    val = val_volumes()
    with torch.autocast("cuda", torch.bfloat16):
        v = [torch.cat(t) for t in zip(*[[i.to(torch.int16).cpu() for i in tok.encode_idx(val[j:j + 4])]
                                         for j in range(0, len(val), 4)])]
    out = {"tok": a.tok, "scales": tok.scales, "codebook_size": tok.codebook_size, "train": [torch.cat(s) for s in toks],
           "train_cond": torch.cat(conds), "cond_names": COND3D_NAMES, "val": v,
           "val_cond": torch.zeros(len(v[0]), COND3D_DIM, dtype=torch.half), "shares": shares}
    torch.save(out, a.out)
    gb = sum(t.numel() * 2 for t in out["train"]) / 1e9
    print(f"{len(out['train'][0])} augmented train / {len(v[0])} val token volumes ({gb:.2f} GB) -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
