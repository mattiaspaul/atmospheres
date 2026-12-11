# Copyright (C) 2026 Mattias Heinrich (University of Luebeck)
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VAR3D-Commercial
#
# This file is part of VAR3D and is dual-licensed: you may use it under the terms of the GNU Affero General
# Public License v3.0 (see LICENSE) or under a separate commercial licence (see LICENSE-COMMERCIAL.md).

"""
VAR3D: next-scale prediction over the K = 10 token scales of the 3D FSQ tokeniser (stage 2).

Training ("all scales at once"): the K next-scale steps are unrolled into one sequence of 26,627 tokens; a single
teacher-forced forward pass with a block-causal mask (a token never sees finer scales) yields the loss of every step.

Attention pattern:
  * global prefix: the coarse scales with xy <= global_max (scales 1-7, 1,283 tokens, padded to a multiple of 64)
    attend block-causally to everything coarser or equal.
  * fine scales (8-10): tokens are re-ordered into 4x4x4 tiles (64 tokens = one attention block). A query tile sees
    the whole prefix, the 3x3x3 same-scale tiles around it (12^3 tokens, window shifted inward at the borders) and
    those tiles of coarser fine scales that overlap this window.
  Every 64x64 block of the mask is therefore either fully visible or fully masked, so the mask maps directly onto a
  block-sparse FlexAttention kernel. The mask is defined by a mask_mod evaluated on per-token index tensors
  (a dense 26.6k^2 boolean mask would need ~700 MB).

Positions: scale-aware 3D RoPE on token-cell centres in units of the finest grid (tokens of different scales that
cover the same anatomy share their phase) + a learned scale (level) embedding + an optional conditioning MLP.

Sampling: a per-layer KV cache keeps keys/values of all coarser scales, so each of the K steps processes only the
tokens of its own scale (one forward pass over the sequence in total). Optional autoguidance with a weaker
snapshot of the same model: logits = l_bad + w (l_good - l_bad).
"""
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from torch.utils.checkpoint import checkpoint

from .tokenizer3d import SCALES3D, down, size_of

_flex = torch.compile(flex_attention)
BLOCK = 64          # attention block = one 4x4x4 token tile
TILE = 4
KOPT = dict(BLOCK_M=64, BLOCK_N=64, BLOCK_M1=32, BLOCK_N1=64, BLOCK_M2=64, BLOCK_N2=32)  # kernel tiles <= BLOCK


@dataclass
class GenConfig3D:
    scales: tuple = field(default_factory=lambda: SCALES3D)
    vocab: int = 1000            # FSQ codebook size
    cvae: int = 256              # tokeniser latent channels (input features of the word embedding)
    dim: int = 768
    depth: int = 11
    heads: int = 12
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    window: int = 3              # tiles (4x4x4 tokens each) -> 12^3-token neighbourhood (informational; see VAR3D.WT)
    global_max: int = 12         # scales with xy <= global_max: global prefix (1,283 tokens + padding)
    rope_base: float = 100.0
    cond_dim: int = 0            # augmentation / domain conditioning (11 in the paper; 0 = unconditional)
    total_steps: int = 256       # unused by VAR3D (kept so that original checkpoint configs load unchanged)
    grad_ckpt: bool = True       # activation checkpointing per block (training)


def rope_angles(zc, yc, xc, head_dim, base):
    """angles [L, head_dim/2] for 3D RoPE: head_dim split into (z, y, x) parts, each even."""
    hz = (head_dim // 3) // 2 * 2
    hy = (head_dim - hz) // 2 // 2 * 2
    hx = head_dim - hz - hy
    out = []
    for pos, d in ((zc, hz), (yc, hy), (xc, hx)):
        inv = base ** (-torch.arange(0, d, 2, dtype=torch.float32) / d)
        out.append(pos[:, None].float() * inv[None])
    return torch.cat(out, 1)


def apply_rope(x, cos, sin):  # x [B, H, L, D]; cos/sin [L, D/2]
    x1, x2 = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2).to(x.dtype)


def sample_logits(logits, top_k=0, top_p=0.0, generator=None):
    """logits [B, T, V] -> sampled indices [B, T] with optional top-k and top-p (nucleus) filtering."""
    if top_k > 0:
        kth = logits.topk(top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p > 0:
        srt, order = logits.sort(dim=-1, descending=True)
        cum = srt.softmax(-1).cumsum(-1)
        remove = cum - srt.softmax(-1) > top_p
        logits = logits.masked_fill(torch.zeros_like(remove).scatter(-1, order, remove), float("-inf"))
    p = logits.softmax(-1)
    return torch.multinomial(p.view(-1, p.shape[-1]), 1, generator=generator).view(p.shape[:-1])


class Block3D(nn.Module):
    """pre-norm transformer block; attention via FlexAttention (block mask) or SDPA (no mask)."""

    def __init__(self, c: GenConfig3D):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(c.dim), nn.LayerNorm(c.dim)
        self.qkv, self.proj = nn.Linear(c.dim, 3 * c.dim), nn.Linear(c.dim, c.dim)
        self.mlp = nn.Sequential(nn.Linear(c.dim, int(c.dim * c.mlp_ratio)), nn.GELU(approximate="tanh"),
                                 nn.Linear(int(c.dim * c.mlp_ratio), c.dim))
        self.heads, self.drop = c.heads, c.dropout

    def forward(self, x, cos, sin, block_mask=None, cache=None):
        """cache: dict with 'k','v' of the previous tokens (generation); new keys/values are appended in place."""
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        if block_mask is not None:
            a = _flex(q, k, v, block_mask=block_mask, kernel_options=KOPT if block_mask.BLOCK_SIZE[0] < 128 else None)
        else:
            a = F.scaled_dot_product_attention(q, k, v)
        x = x + F.dropout(self.proj(a.transpose(1, 2).reshape(B, L, D)), self.drop, self.training)
        return x + F.dropout(self.mlp(self.ln2(x)), self.drop, self.training)


def _init(m):
    if isinstance(m, (nn.Linear, nn.Embedding)):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)


class VAR3D(nn.Module):
    """VAR transformer in 3D with tile-aligned local attention (every attention block is full or empty).

    Token order ('model order'): the coarse scales (xy <= global_max) row-major, padded to a multiple of BLOCK
    ('prefix', attended globally and block-causally); every finer scale in 4x4x4 tiles (= one 64-token attention
    block), tiles row-major. A query tile on a fine scale sees: all prefix tokens; same-scale tiles in a 3x3x3 tile
    window (shifted inward at the borders); coarser fine-scale tiles overlapping that window projected onto their
    grid; block-causal always. Sequence position 0 of every scale is fed with the (downsampled) accumulated
    reconstruction of the coarser scales; scale 1 gets the learned start token `sos`."""

    def __init__(self, c: GenConfig3D = None):
        super().__init__()
        self.c = c = c or GenConfig3D()
        self.scales = tuple(tuple(s) for s in c.scales)
        T, WT = TILE, 3
        # ---- per-token index tensors (level, grid size, position, tiled?, padding?) in model order ----------------
        cols = {k: [] for k in ("lv", "sz", "sxy", "z", "y", "x", "tiled", "pad")}
        self.perms, self.counts, self.offsets = [], [], []        # per scale: model order -> row-major index
        pos = 0
        for k, s in enumerate(self.scales):
            sz, sxy, _ = size_of(s)
            z, y, x = (t.flatten() for t in torch.meshgrid(torch.arange(sz), torch.arange(sxy), torch.arange(sxy),
                                                            indexing="ij"))
            tiled = sxy > c.global_max
            if tiled:      # re-order into 4x4x4 tiles: sort by (tile index, position inside the tile)
                assert sz % T == 0 and sxy % T == 0, s
                key = ((((z // T) * (sxy // T) + y // T) * (sxy // T) + x // T) * T ** 3 +
                       ((z % T) * T + y % T) * T + x % T)
                order = torch.argsort(key)
                z, y, x = z[order], y[order], x[order]
            else:
                order = torch.arange(z.numel())
            n = z.numel()
            self.perms.append(order); self.counts.append(n); self.offsets.append(pos)
            for name, v in dict(lv=torch.full((n,), k), sz=torch.full((n,), sz), sxy=torch.full((n,), sxy), z=z, y=y,
                                x=x, tiled=torch.full((n,), int(tiled)), pad=torch.zeros(n, dtype=torch.long)).items():
                cols[name].append(v)
            pos += n
            nxt_tiled = k + 1 < len(self.scales) and size_of(self.scales[k + 1])[1] > c.global_max
            last = k + 1 == len(self.scales)                     # all scales global: pad the end of the sequence
            if not tiled and (nxt_tiled or last) and pos % BLOCK:          # pad the prefix to a block boundary
                npad = BLOCK - pos % BLOCK
                for name in cols:
                    cols[name].append(torch.full((npad,), 1 if name == "pad" else (k if name == "lv" else 0)))
                pos += npad
                self.prefix_pad = (pos - npad, npad)
        g = {k: torch.cat(v) for k, v in cols.items()}
        self.Lp, self.L = pos, sum(self.counts)                  # padded / real sequence length
        assert self.Lp % BLOCK == 0, self.Lp
        # ---- scale-aware 3D RoPE: token-cell centres in units of the finest grid ---------------------------------
        fz, fxy = self.scales[-1]
        real = g["pad"] == 0
        zc = torch.where(real, (g["z"] + 0.5) * fz / g["sz"].clamp(min=1), torch.zeros(()))
        yc = torch.where(real, (g["y"] + 0.5) * fxy / g["sxy"].clamp(min=1), torch.zeros(()))
        xc = torch.where(real, (g["x"] + 0.5) * fxy / g["sxy"].clamp(min=1), torch.zeros(()))
        ang = rope_angles(zc, yc, xc, c.dim // c.heads, c.rope_base)
        self.register_buffer("cos", ang.cos(), persistent=False)
        self.register_buffer("sin", ang.sin(), persistent=False)
        # ---- tile coordinates and the (inward-shifted) 3x3x3 tile window of every token ---------------------------
        tz, ty, tx = g["z"] // T, g["y"] // T, g["x"] // T
        ntz, ntxy = (g["sz"] // T).clamp(min=1), (g["sxy"] // T).clamp(min=1)
        lo = [(t - WT // 2).clamp(min=0).minimum(n - WT).clamp(min=0) for t, n in ((tz, ntz), (ty, ntxy), (tx, ntxy))]
        for name, t in dict(lv=g["lv"], tiled=g["tiled"], pad=g["pad"], tz=tz, ty=ty, tx=tx, ntz=ntz, ntxy=ntxy,
                            loz=lo[0], loy=lo[1], lox=lo[2]).items():
            self.register_buffer("g_" + name, t.int(), persistent=False)
        self.WT = WT
        # ---- parameters --------------------------------------------------------------------------------------------
        self.sos = nn.Parameter(torch.randn(1, 1, c.dim) * 0.02)
        self.word_embed = nn.Linear(c.cvae, c.dim)
        self.lvl = nn.Embedding(len(self.scales), c.dim)
        self.cond = (nn.Sequential(nn.Linear(c.cond_dim, c.dim), nn.SiLU(), nn.Linear(c.dim, c.dim))
                     if c.cond_dim else None)
        self.blocks = nn.ModuleList([Block3D(c) for _ in range(c.depth)])
        self.ln_out, self.head = nn.LayerNorm(c.dim), nn.Linear(c.dim, c.vocab)
        self.apply(_init)
        self._masks = {}

    # ---- attention mask -------------------------------------------------------------------------------------
    def mask_mod(self, q_off=0):
        """FlexAttention mask_mod (query index q, key index k in model order). q_off shifts the query indices for
        the KV-cached generation steps, where the queries are only the tokens of the current scale."""
        g, W = self, self.WT

        def mm(b, h, q, k):
            q = q + q_off
            causal = g.g_lv[k] <= g.g_lv[q]                       # block-causal: never look at finer scales
            same = g.g_lv[k] == g.g_lv[q]
            # same scale: key tile inside the query's 3x3x3 tile window
            near_same = ((g.g_tz[k] >= g.g_loz[q]) & (g.g_tz[k] < g.g_loz[q] + W) &
                         (g.g_ty[k] >= g.g_loy[q]) & (g.g_ty[k] < g.g_loy[q] + W) &
                         (g.g_tx[k] >= g.g_lox[q]) & (g.g_tx[k] < g.g_lox[q] + W))

            def overlap(lo_q, n_q, t_k, n_k):   # key tile [t,t+1)/n_k overlaps the query window [lo,lo+W)/n_q
                return (t_k * n_q < (lo_q + W) * n_k) & ((t_k + 1) * n_q > lo_q * n_k)
            # coarser fine scale: key tile overlaps the query window projected onto the key's tile grid
            near_coarse = (overlap(g.g_loz[q], g.g_ntz[q], g.g_tz[k], g.g_ntz[k]) &
                           overlap(g.g_loy[q], g.g_ntxy[q], g.g_ty[k], g.g_ntxy[k]) &
                           overlap(g.g_lox[q], g.g_ntxy[q], g.g_tx[k], g.g_ntxy[k]))
            # prefix keys are always visible; tiled keys only if local
            local = (g.g_tiled[k] == 0) | torch.where(same, near_same, near_coarse)
            ok = causal & ((g.g_tiled[q] == 0) | local) & (g.g_pad[k] == 0)
            return ok | ((g.g_pad[q] == 1) & (k == 0))          # pad queries only see the SOS token (no empty rows)
        return mm

    def block_mask(self, q_off=0, q_len=None, kv_len=None):
        key = (q_off, q_len, kv_len, self.cos.device)
        if key not in self._masks:
            self._masks[key] = create_block_mask(self.mask_mod(q_off), None, None, q_len or self.Lp,
                                                 kv_len or self.Lp, device=self.cos.device, BLOCK_SIZE=BLOCK,
                                                 _compile=True)
        return self._masks[key]

    # ---- token order helpers ----------------------------------------------------------------------------------
    def to_model_order(self, k, t):
        """[B, C, z, y, x] (row-major) -> [B, n_k, C] in model order for scale k."""
        return t.flatten(2).transpose(1, 2)[:, self.perms[k].to(t.device)]

    def targets(self, idxs):
        """per-scale index maps -> [B, L] targets in model order (no padding)."""
        return torch.cat([i.flatten(1)[:, self.perms[k].to(i.device)] for k, i in enumerate(idxs)], 1)

    def _embed(self, inputs, B, cond):
        x = [self.sos.expand(B, -1, -1)]
        for k, z in enumerate(inputs, start=1):
            if hasattr(self, "prefix_pad") and self.offsets[k] > self.prefix_pad[0] and \
                    self.offsets[k - 1] < self.prefix_pad[0]:
                x.append(torch.zeros(B, self.prefix_pad[1], self.c.dim, device=z.device, dtype=x[0].dtype))
            x.append(self.word_embed(self.to_model_order(k, z)))
        if hasattr(self, "prefix_pad") and self.prefix_pad[0] == self.L and len(inputs) == len(self.scales) - 1:
            x.append(torch.zeros(B, self.prefix_pad[1], self.c.dim, device=x[0].device, dtype=x[0].dtype))
        x = torch.cat(x, 1)
        x = x + self.lvl(self.g_lv[:x.shape[1]])
        if self.cond is not None:
            c = cond if cond is not None else torch.zeros(B, self.c.cond_dim, device=x.device)
            x = x + self.cond(c.to(x.dtype))[:, None]
        return x

    def real_index(self):
        if not hasattr(self, "_real"):
            self._real = (self.g_pad == 0).nonzero().squeeze(1)
        return self._real

    def forward(self, inputs, cond=None):
        """Teacher forcing over all scales in one pass; inputs = tokenizer.var_inputs(idxs) (K-1 maps).
        Returns logits [B, L, vocab] in model order (targets: self.targets(idxs))."""
        B = inputs[0].shape[0]
        x = self._embed(inputs, B, cond)
        bm = self.block_mask()
        for b in self.blocks:
            if self.c.grad_ckpt and self.training:
                x = checkpoint(b, x, self.cos, self.sin, bm, use_reentrant=False)
            else:
                x = b(x, self.cos, self.sin, block_mask=bm)
        return self.head(self.ln_out(x[:, self.real_index()]))

    # ---- generation (KV cache, one pass in total) -------------------------------------------------------------
    @torch.no_grad()
    def generate(self, tokenizer, n, temperature=1.0, top_k=0, top_p=0.0, generator=None, guide=None, w=1.0,
                 cond=None):
        """Sample n token pyramids, coarse to fine (K steps). guide: weaker snapshot of the same model for
        autoguidance (Karras et al. 2024), active if w != 1; it runs alongside with its own KV cache and the
        logits are extrapolated as l_guide + w (l_model - l_guide). Returns K index maps [n, z, y, x]."""
        models = [self] + ([guide] if guide is not None and w != 1.0 else [])
        caches = [[{} for _ in m.blocks] for m in models]
        idxs, f_hat, nxt = [], 0, None
        for k, s in enumerate(self.scales):
            size = size_of(s)
            lg = [m._step(nxt, n, k, cond, cache) for m, cache in zip(models, caches)]
            logits = lg[0] if len(lg) == 1 else lg[1] + w * (lg[0] - lg[1])           # autoguidance
            tok = sample_logits(logits / max(temperature, 1e-6), top_k, top_p, generator)     # model order
            idx = torch.empty_like(tok)
            idx[:, self.perms[k].to(tok.device)] = tok                                      # -> row-major
            idxs.append(idx.view(n, *size))
            if k + 1 < len(self.scales):     # input of the next scale: accumulated reconstruction, downsampled
                f_hat = f_hat + tokenizer.scale_contribution(k, idxs[-1])
                nxt = down(f_hat, size_of(self.scales[k + 1]))
        return idxs

    def _step(self, inp, n, k, cond, cache):
        """Tokens of scale k (+ the prefix padding that follows it) against the cached keys/values of all coarser
        scales; returns the logits of the real tokens of scale k."""
        start, cnt = self.offsets[k], self.counts[k]
        x = self.sos.expand(n, -1, -1) if k == 0 else self.word_embed(self.to_model_order(k, inp))
        end = start + cnt
        if hasattr(self, "prefix_pad") and end == self.prefix_pad[0]:
            x = torch.cat([x, torch.zeros(n, self.prefix_pad[1], self.c.dim, device=x.device, dtype=x.dtype)], 1)
            end += self.prefix_pad[1]
        sl = slice(start, end)
        x = x + self.lvl(self.g_lv[sl])
        if self.cond is not None:
            c = cond if cond is not None else torch.zeros(n, self.c.cond_dim, device=x.device)
            x = x + self.cond(c.to(x.dtype))[:, None]
        tiled = bool(self.g_tiled[start])
        # mask needed on fine scales and for the step that appends the prefix padding (pad keys are never visible)
        bm = self.block_mask(q_off=start, q_len=end - start, kv_len=end) if tiled or end != start + cnt else None
        for b, c in zip(self.blocks, cache):
            # prefix scales: all cached keys are allowed (block-causal, global) -> no mask needed
            x = b(x, self.cos[sl], self.sin[sl], block_mask=bm, cache=c)
        return self.head(self.ln_out(x[:, :cnt])).float()

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def config_dict(self):
        return asdict(self.c)
