# Copyright (C) 2026 Mattias Heinrich (University of Luebeck)
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VAR3D-Commercial
#
# This file is part of VAR3D and is dual-licensed: you may use it under the terms of the GNU Affero General
# Public License v3.0 (see LICENSE) or under a separate commercial licence (see LICENSE-COMMERCIAL.md).

"""
Validation metrics used while training the tokeniser (images in [0, 1], [N, C, H, W]; C = 1 is replicated to RGB).
  fid(real, fake)          Inception-v3 FID (torch-fidelity weights, same numbers as pytorch-fid)
  recon_metrics(x, y)      PSNR / LPIPS (AlexNet) for reconstructions
"""
import numpy as np
import torch
from scipy import linalg

_cache = {}


def _rgb(x):
    return x.expand(-1, 3, -1, -1) if x.shape[1] == 1 else x


def _batches(x, bs=128):
    for i in range(0, len(x), bs):
        yield x[i:i + bs].cuda().float()


@torch.no_grad()
def inception_features(x):
    if "inc" not in _cache:
        from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
        _cache["inc"] = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"]).cuda().eval()
    out = []
    for b in _batches(x):
        u8 = (_rgb(b).clamp(0, 1) * 255).round().to(torch.uint8)  # torch-fidelity expects uint8 at any size
        out.append(_cache["inc"](u8)[0].double().cpu())
    return torch.cat(out)


@torch.no_grad()
def frechet(f1, f2):
    f1, f2 = f1.numpy(), f2.numpy()
    mu1, mu2, s1, s2 = f1.mean(0), f2.mean(0), np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2).real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def fid(real, fake, real_feats=None):
    return frechet(real_feats if real_feats is not None else inception_features(real), inception_features(fake))


@torch.no_grad()
def recon_metrics(x, y):
    """PSNR and LPIPS (AlexNet) between two [N,C,H,W] tensors in [0,1]."""
    if "lpips" not in _cache:
        import lpips
        _cache["lpips"] = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
    ps, lp = [], []
    for a, b in zip(_batches(x, 64), _batches(y, 64)):
        ps.append(10 * torch.log10(1 / ((a - b) ** 2).mean((1, 2, 3))))
        lp.append(_cache["lpips"](_rgb(a) * 2 - 1, _rgb(b) * 2 - 1).flatten())
    return torch.cat(ps).mean().item(), torch.cat(lp).mean().item()
