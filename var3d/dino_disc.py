# Copyright (C) 2026 Mattias Heinrich (University of Luebeck)
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VAR3D-Commercial
#
# This file is part of VAR3D and is dual-licensed: you may use it under the terms of the GNU Affero General
# Public License v3.0 (see LICENSE) or under a separate commercial licence (see LICENSE-COMMERCIAL.md).

"""
Projected discriminator on frozen DINOv2-S features (StyleGAN-T / ADD style): intermediate patch tokens of several
transformer blocks, each fed to a small trainable head (spectral-norm 1D convs over the token sequence) that outputs
per-token real/fake logits. Differentiable augmentation (translation + cutout) on both real and fake inputs.
Gradients flow through the frozen backbone to the generator; only the heads are trained.
Used for the tokeniser GAN loss on 2D slices (axial / coronal / sagittal) of the 3D reconstructions.
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def diff_augment(x, translate=0.125, cutout=0.25):
    """DiffAugment (Zhao et al. 2020): random translation with zero padding + one random cutout square per image."""
    B, _, H, W = x.shape
    sh = (torch.randint(-int(H * translate), int(H * translate) + 1, (B,), device=x.device),
          torch.randint(-int(W * translate), int(W * translate) + 1, (B,), device=x.device))
    gy, gx = torch.meshgrid(torch.arange(H, device=x.device), torch.arange(W, device=x.device), indexing="ij")
    src_y = (gy[None] - sh[0][:, None, None]).clamp(-1, H)
    src_x = (gx[None] - sh[1][:, None, None]).clamp(-1, W)
    valid = (src_y >= 0) & (src_y < H) & (src_x >= 0) & (src_x < W)
    idx = (src_y.clamp(0, H - 1) * W + src_x.clamp(0, W - 1)).flatten(1)
    x = x.flatten(2).gather(2, idx[:, None].expand(-1, x.shape[1], -1)).view_as(x) * valid[:, None]
    ch, cw = int(H * cutout), int(W * cutout)
    cy = torch.randint(0, H - ch + 1, (B,), device=x.device)[:, None, None]
    cx = torch.randint(0, W - cw + 1, (B,), device=x.device)[:, None, None]
    keep = ~((gy[None] >= cy) & (gy[None] < cy + ch) & (gx[None] >= cx) & (gx[None] < cx + cw))
    return x * keep[:, None]


class Head(nn.Module):
    def __init__(self, dim=384, hidden=256):
        super().__init__()
        self.net = nn.Sequential(spectral_norm(nn.Conv1d(dim, hidden, 9, padding=4, padding_mode="circular")),
                                 nn.LeakyReLU(0.2, True), spectral_norm(nn.Conv1d(hidden, 1, 1)))

    def forward(self, tokens):  # [B, N, D] -> [B, N]
        return self.net(tokens.transpose(1, 2)).squeeze(1)


class DinoDiscriminator(nn.Module):
    def __init__(self, layers=(2, 5, 8, 11), augment=True):
        super().__init__()
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoModel
        self.dino = AutoModel.from_pretrained("facebook/dinov2-small").eval().requires_grad_(False)
        self.layers, self.augment = layers, augment
        self.heads = nn.ModuleList([Head(self.dino.config.hidden_size) for _ in layers])
        self.register_buffer("mean", torch.tensor(MEAN)[None, :, None, None], persistent=False)
        self.register_buffer("std", torch.tensor(STD)[None, :, None, None], persistent=False)

    def train(self, mode=True):  # the backbone always stays in eval mode
        super().train(mode)
        self.dino.eval()
        return self

    def forward(self, x):  # x in [0,1], [B, C, H, W] -> logits [B, n_layers * n_tokens]
        x = x.expand(-1, 3, -1, -1) if x.shape[1] == 1 else x
        if self.augment:
            x = diff_augment(x)
        x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
        hs = self.dino(pixel_values=(x - self.mean) / self.std, output_hidden_states=True).hidden_states
        return torch.cat([h(hs[l + 1][:, 1:]) for l, h in zip(self.layers, self.heads)], 1)  # drop CLS token
