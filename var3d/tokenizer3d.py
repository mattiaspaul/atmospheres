# Copyright (C) 2026 Mattias Heinrich (University of Luebeck)
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VAR3D-Commercial
#
# This file is part of VAR3D and is dual-licensed: you may use it under the terms of the GNU Affero General
# Public License v3.0 (see LICENSE) or under a separate commercial licence (see LICENSE-COMMERCIAL.md).

"""
Multi-scale residual FSQ tokeniser for 3D CT volumes (stage 1 of VAR3D).

  input  x  [B, 1, 64, 256, 256]  (z, rows, cols) at 2 x 1 x 1 mm, HU window [-150, 350] mapped to [0, 1]
  Haar 2x2x2 stem (lossless)      -> [B, 8, 32, 128, 128]
  conv encoder (3 levels, strides (2,2,2) then (1,2,2)) -> latent f [B, 256, 16, 32, 32]
  residual multi-scale FSQ over the K = 10 scales of SCALES3D (26,627 tokens, codebook 8x5x5x5 = 1000)
  mirrored decoder -> 8 channels -> inverse Haar -> x_hat

The network is fully convolutional (no attention): it is trained on sub-volumes and encodes whole volumes.
Scales are given as (z, xy) sizes of the token map; the last one must equal the latent shape.
"""
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# (z, xy) token-map sizes, coarse to fine; z : xy = 1 : 2 follows the 128 x 256 x 256 mm field of view, so tokens are
# roughly isotropic at every scale. 1 + 4 + 18 + 32 + 108 + 256 + 864 + 2048 + 6912 + 16384 = 26,627 tokens.
SCALES3D = ((1, 1), (1, 2), (2, 3), (2, 4), (3, 6), (4, 8), (6, 12), (8, 16), (12, 24), (16, 32))


def haar3d(x):
    """[B, C, D, H, W] -> [B, 8C, D/2, H/2, W/2] orthonormal 3D Haar transform (lossless, invertible)."""
    def split(t, dim):
        a, b = t.unfold(dim, 2, 2).unbind(-1)
        return (a + b) / 2 ** 0.5, (a - b) / 2 ** 0.5
    out = [x]
    for dim in (2, 3, 4):
        out = [s for t in out for s in split(t, dim)]
    return torch.cat(out, 1)


def ihaar3d(y):
    """Inverse of haar3d."""
    parts = list(y.chunk(8, 1))
    for dim in (4, 3, 2):
        merged = []
        for lo, hi in zip(parts[0::2], parts[1::2]):
            a, b = (lo + hi) / 2 ** 0.5, (lo - hi) / 2 ** 0.5
            merged.append(torch.stack([a, b], dim + 1).flatten(dim, dim + 1))
        parts = merged
    return parts[0]


def norm(c):
    return nn.GroupNorm(32 if c % 32 == 0 else 8, c, eps=1e-6)


class ResBlock3D(nn.Module):
    def __init__(self, cin, cout, norm_fn=norm):
        super().__init__()
        self.n1, self.c1 = norm_fn(cin), nn.Conv3d(cin, cout, 3, padding=1)
        self.n2, self.c2 = norm_fn(cout), nn.Conv3d(cout, cout, 3, padding=1)
        self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return self.skip(x) + h


@dataclass
class Tok3DConfig:
    channels: tuple = (64, 128, 256)          # encoder channels per level (after the Haar stem)
    dec_channels: tuple = (64, 128, 256)      # decoder channels (widened decoder: 96, 192, 384)
    strides: tuple = ((2, 2, 2), (1, 2, 2))   # between levels (z, y, x)
    res_blocks: int = 2
    dec_res_blocks: int = 3
    dec_groups: int = 0                       # decoder GroupNorm groups (0: default 32; a widened decoder keeps the
                                              # group SIZE of its source, e.g. 64/128/256 -> 96/192/384 uses 48)
    mid_blocks: int = 2
    emb_dim: int = 256
    checkpoint: bool = True                   # activation checkpointing per ResBlock (memory)
    levels: tuple = (8, 5, 5, 5)              # FSQ levels -> 1000 codes (10 bit)
    scales: tuple = field(default_factory=lambda: SCALES3D)


class Seq(nn.ModuleList):
    def __init__(self, mods, ckpt):
        super().__init__(mods)
        self.ckpt = ckpt

    def forward(self, x):
        for m in self:
            x = checkpoint(m, x, use_reentrant=False) if self.ckpt and self.training and isinstance(m, ResBlock3D) else m(x)
        return x


class Encoder3D(nn.Module):
    def __init__(self, c: Tok3DConfig):
        super().__init__()
        ch = c.channels
        mods = [nn.Conv3d(8, ch[0], 3, padding=1)]
        for i, cc in enumerate(ch):
            cin = ch[max(i - 1, 0)]
            mods += [ResBlock3D(cin if j == 0 else cc, cc) for j in range(c.res_blocks)]
            if i < len(ch) - 1:
                mods.append(nn.Conv3d(cc, cc, 3, stride=c.strides[i], padding=1))
        mods += [ResBlock3D(ch[-1], ch[-1]) for _ in range(c.mid_blocks)]
        mods += [norm(ch[-1]), nn.SiLU(), nn.Conv3d(ch[-1], c.emb_dim, 1)]
        self.net = Seq(mods, c.checkpoint)

    def forward(self, x):
        return self.net(haar3d(x * 2 - 1))


class Up(nn.Module):
    def __init__(self, c, scale):
        super().__init__()
        self.scale, self.conv = scale, nn.Conv3d(c, c, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=self.scale, mode="nearest"))


class Decoder3D(nn.Module):
    def __init__(self, c: Tok3DConfig):
        super().__init__()
        ch = c.dec_channels[::-1]
        nf = (lambda n: nn.GroupNorm(c.dec_groups, n, eps=1e-6)) if c.dec_groups else norm
        mods = [nn.Conv3d(c.emb_dim, ch[0], 3, padding=1)]
        mods += [ResBlock3D(ch[0], ch[0], nf) for _ in range(c.mid_blocks)]
        strides = c.strides[::-1]
        for i, cc in enumerate(ch):
            cin = ch[max(i - 1, 0)]
            mods += [ResBlock3D(cin if j == 0 else cc, cc, nf) for j in range(c.dec_res_blocks)]
            if i < len(ch) - 1:
                mods.append(Up(cc, strides[i]))
        mods += [nf(ch[-1]), nn.SiLU(), nn.Conv3d(ch[-1], 8, 3, padding=1)]
        self.net = Seq(mods, c.checkpoint)

    @property
    def last_layer(self):
        return self.net[-1].weight

    def forward(self, z):
        return (ihaar3d(self.net(z)) + 1) / 2


@torch.no_grad()
def widen_decoder(src: Decoder3D, dst: Decoder3D, init_std=0.02):
    """Function-preserving widening (Net2Net-style, zero-outgoing variant): dst (wider, same depth/structure) computes
    exactly src's output at initialisation. Old channels occupy the first indices of every layer; new channels get
    random incoming weights and ZERO weights into old channels / the output, so they start silent but receive
    gradients. GroupNorm: dst must keep src's group size (Tok3DConfig.dec_groups), so the old channels keep exactly
    their groups and the new channels form new groups. Used for the 'widened decoder' variant of the paper."""
    def copy(s, d):
        if isinstance(s, nn.Conv3d):
            co, ci = s.weight.shape[:2]
            d.weight.normal_(0, init_std)
            d.weight[:co, :ci] = s.weight
            d.weight[:co, ci:] = 0                      # new inputs -> old outputs: silent
            if d.bias is not None:
                d.bias.zero_(); d.bias[:co] = s.bias
            if d.weight.shape[0] == 8:                   # output conv: only old channels contribute
                d.weight[:, ci:] = 0
        elif isinstance(s, nn.GroupNorm):
            n = s.num_channels
            assert n // s.num_groups == d.num_channels // d.num_groups, "widened GroupNorm must keep the group size"
            d.weight.fill_(1); d.bias.zero_()
            d.weight[:n] = s.weight; d.bias[:n] = s.bias
        else:
            for cs, cd in zip(s.children(), d.children()):
                copy(cs, cd)
    assert len(src.net) == len(dst.net)
    copy(src.net, dst.net)
    return dst


class FSQ(nn.Module):
    """Finite scalar quantisation (Mentzer et al. 2024): project to len(levels) dims, bound with a scaled tanh,
    round to the levels (straight-through gradient), project back. Index = mixed-radix number of the rounded coords."""

    def __init__(self, levels=(8, 5, 5, 5), dim=256):
        super().__init__()
        self.register_buffer("_levels", torch.tensor(levels, dtype=torch.float32))
        self.register_buffer("_basis", torch.cumprod(torch.tensor([1] + list(levels[:-1])), 0))
        self.codebook_size = int(torch.tensor(levels).prod())
        self.in_proj, self.out_proj = nn.Linear(dim, len(levels)), nn.Linear(len(levels), dim)

    def forward(self, z):  # [B, C, D, H, W] -> (z_q, idx [B, D, H, W])
        h = self.in_proj(z.movedim(1, -1))
        s = (torch.tanh(h.float()) + 1) / 2 * (self._levels - 1)
        r = s.round()
        idx = (r * self._basis).sum(-1).long()
        coords = (s + (r - s).detach()) / (self._levels - 1) * 2 - 1    # straight-through estimator
        return self.out_proj(coords.to(h.dtype)).movedim(-1, 1), idx

    def codes(self, idx):
        """indices -> projected code vectors (inverse of the index computation in forward)."""
        coords = (idx.long().unsqueeze(-1) // self._basis) % self._levels.long()
        coords = coords.float() / (self._levels - 1) * 2 - 1
        return self.out_proj(coords.to(self.out_proj.weight.dtype)).movedim(-1, 1)


class Phi3D(nn.Module):
    """phi(h) = (1 - a) h + a Conv3x3x3(h), a = 0.5: refines an upsampled scale contribution (as in VAR)."""

    def __init__(self, dim, a=0.5):
        super().__init__()
        self.conv, self.a = nn.Conv3d(dim, dim, 3, padding=1), a

    def forward(self, h):
        return h.mul(1 - self.a) + self.conv(h).mul(self.a)


def size_of(s, full=None, latent=None):
    """Token-map size (z, y, x) of scale s = (z, xy). For training sub-volumes (latent != full latent) the scale is
    shrunk proportionally."""
    if full is None or latent is None or tuple(latent) == (full[0], full[1], full[1]):
        return (s[0], s[1], s[1])
    return tuple(max(1, round(si * l / f)) for si, l, f in zip((s[0], s[1], s[1]), latent, (full[0], full[1], full[1])))


def down(x, size):
    """non-trainable area averaging to a coarser token grid."""
    return x if tuple(x.shape[-3:]) == tuple(size) else F.interpolate(x, size=size, mode="area")


def up(x, size):
    """trilinear upsampling to the latent grid."""
    return x if tuple(x.shape[-3:]) == tuple(size) else F.interpolate(x, size=size, mode="trilinear",
                                                                       align_corners=False)


class FSQTokenizer3D(nn.Module):
    """Encoder + residual multi-scale FSQ + decoder.

    Residual quantisation (quantize): with r_1 = f,
        q_k   = FSQ(down_k(r_k))                 tokens of scale k
        h_k   = phi_g(k)(up(q_k))                contribution of scale k on the latent grid
        f_hat = sum_k h_k,  r_{k+1} = r_k - h_k  each scale quantises what the coarser ones leave
    The decoder sees f_hat. Four phi convolutions are shared by consecutive scales; for K = 10 the groups are
    scales {1-3}, {4-5}, {6-7}, {8-10} (see _phi)."""

    def __init__(self, c: Tok3DConfig = None, n_phi=4):
        super().__init__()
        self.config = c = c or Tok3DConfig()
        self.scales = tuple(tuple(s) for s in c.scales)
        self.levels = tuple(c.levels)
        self.encoder, self.decoder = Encoder3D(c), Decoder3D(c)
        self.fsq = FSQ(c.levels, c.emb_dim)
        self.phi = nn.ModuleList([Phi3D(c.emb_dim) for _ in range(n_phi)])

    @property
    def codebook_size(self):
        return self.fsq.codebook_size

    def _phi(self, k):
        """Shared phi by relative scale position (as in VAR): index floor(k / (K-1) * n_phi), clipped.
        K = 10, n_phi = 4 (k 0-based): k = 0,1,2 -> 0; 3,4 -> 1; 5,6 -> 2; 7,8,9 -> 3."""
        K = len(self.scales)
        return self.phi[min(int(k / max(K - 1, 1) * len(self.phi)), len(self.phi) - 1)]

    def scale_contribution(self, k, idx, latent=None):
        """h_k = phi(up(codes(idx_k))) on the latent grid (used for decoding and for the generator inputs)."""
        h = up(self.fsq.codes(idx), latent or size_of(self.scales[-1]))
        return self._phi(k)(h)

    def quantize(self, f):
        """residual multi-scale quantisation of the latent f -> (f_hat, list of per-scale index maps)."""
        rest, f_hat, idxs = f, torch.zeros_like(f), []
        lat = tuple(f.shape[-3:])
        for k, s in enumerate(self.scales):
            q, idx = self.fsq(down(rest, size_of(s, self.scales[-1], lat)))
            h = self._phi(k)(up(q, lat))
            f_hat, rest = f_hat + h, rest - h
            idxs.append(idx)
        return f_hat, idxs

    def forward(self, x):
        f_hat, idxs = self.quantize(self.encoder(x))
        return self.decoder(f_hat), idxs

    @torch.no_grad()
    def encode_idx(self, x):
        return self.quantize(self.encoder(x))[1]

    def idx_to_fhat(self, idxs):
        return sum(self.scale_contribution(k, i) for k, i in enumerate(idxs))

    def var_inputs(self, idxs):
        """Teacher-forcing inputs of the generator: for scale k+1 (k = 0..K-2) the accumulated reconstruction of
        scales <= k, downsampled to the grid of scale k+1. Scale 1 gets a learned start token instead."""
        out, f_hat = [], 0
        for k in range(len(self.scales) - 1):
            f_hat = f_hat + self.scale_contribution(k, idxs[k])
            out.append(down(f_hat, size_of(self.scales[k + 1])))
        return out

    @torch.no_grad()
    def decode_idx(self, idxs):
        return self.decoder(self.idx_to_fhat(idxs))


def load_tokenizer3d(path, device="cuda"):
    """Tokeniser checkpoint (scripts/train_tokenizer.py) -> eval-mode FSQTokenizer3D (no activation checkpointing)."""
    import dataclasses
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dataclasses.replace(Tok3DConfig(**ck["config"]), checkpoint=False)
    tok = FSQTokenizer3D(cfg)
    tok.load_state_dict(ck["model"])
    return tok.to(device).eval().requires_grad_(False)
