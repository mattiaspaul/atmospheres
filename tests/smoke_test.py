# Copyright (C) 2026 Mattias Heinrich (University of Luebeck)
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VAR3D-Commercial
#
# This file is part of VAR3D and is dual-licensed: you may use it under the terms of the GNU Affero General
# Public License v3.0 (see LICENSE) or under a separate commercial licence (see LICENSE-COMMERCIAL.md).

"""
CPU smoke test (seconds, no data, no weights):
  CUDA_VISIBLE_DEVICES="" python tests/smoke_test.py

1. Haar stem is lossless; phi sharing groups for K = 10 are {1-3}, {4-5}, {6-7}, {8-10}.
2. Paper-size models are only *constructed* (parameter counts, token counts, prefix length).
3. A tiny tokeniser (5 scales up to 8x16x16 tokens) and a tiny VAR3D (2 layers, width 64; scales 1-3 global
   prefix, scales 4-5 tiled with local attention) run: tokenise -> teacher-forced forward + loss + backward ->
   KV-cached generation with autoguidance -> decode.
4. Checks that every 64x64 block of the attention mask is either full or empty (block-sparse kernel assumption) and
   that the KV-cached generation reproduces the logits of a teacher-forced pass over the generated tokens.
Attention backend: the compiled FlexAttention kernel is tried first (as used on GPU). If it cannot be compiled on the
CPU, the forward passes and the generation use eager (uncompiled) FlexAttention with the same block masks, and the
backward pass uses a dense boolean mask built from the same mask_mod + scaled_dot_product_attention (PyTorch has no
FlexAttention backward on CPU); both are checked to agree.
"""
import sys
import time
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_mask

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import var3d.var3d as V  # noqa: E402
from var3d.tokenizer3d import FSQTokenizer3D, Tok3DConfig, haar3d, ihaar3d  # noqa: E402

warnings.filterwarnings("ignore", message="flex_attention called without torch.compile")
torch.manual_seed(0)
torch.set_num_threads(min(8, torch.get_num_threads()))
assert not torch.cuda.is_available(), "run on CPU: CUDA_VISIBLE_DEVICES=''"
t_start = time.time()


def ok(msg):
    print(f"[ok] {msg}", flush=True)


# ---- 1. basic invariants ---------------------------------------------------------------------------------------
x = torch.rand(2, 1, 8, 16, 16)
assert torch.allclose(ihaar3d(haar3d(x)), x, atol=1e-6)
ok("Haar stem is invertible")

paper_tok = FSQTokenizer3D(Tok3DConfig(checkpoint=False))
groups = [list(paper_tok.phi).index(paper_tok._phi(k)) for k in range(10)]
assert groups == [0, 0, 0, 1, 1, 2, 2, 3, 3, 3], groups
n_tok = sum(p.numel() for p in paper_tok.parameters()) / 1e6
ok(f"paper tokeniser: {n_tok:.1f}M params, phi group per scale {groups}, codebook {paper_tok.codebook_size}")

paper_var = V.VAR3D(V.GenConfig3D(cond_dim=11))
prefix = sum(paper_var.counts[:7])
ok(f"paper VAR3D: {paper_var.num_params() / 1e6:.1f}M params, {paper_var.L} tokens "
   f"(padded {paper_var.Lp}), global prefix {prefix} tokens")
assert paper_var.L == 26627 and prefix == 1283
del paper_tok, paper_var

# ---- 2. tiny models -----------------------------------------------------------------------------------------------
SCALES = ((1, 1), (1, 2), (2, 4), (4, 8), (8, 16))
tok = FSQTokenizer3D(Tok3DConfig(channels=(8, 16, 32), dec_channels=(8, 16, 32), emb_dim=32, checkpoint=False,
                                 scales=SCALES)).eval()
x = torch.rand(2, 1, 32, 128, 128)               # latent 8 x 16 x 16 = last scale
with torch.no_grad():
    f = tok.encoder(x)
    f_hat, idxs = tok.quantize(f)
    rec = tok.decoder(f_hat)
assert tuple(f.shape) == (2, 32, 8, 16, 16) and rec.shape == x.shape
assert [tuple(i.shape[1:]) for i in idxs] == [(s[0], s[1], s[1]) for s in SCALES]
assert torch.allclose(tok.idx_to_fhat(idxs), f_hat, atol=1e-4)   # tokens alone reproduce the quantised latent
ok(f"tiny tokeniser: {tuple(x.shape)} -> {sum(i[0].numel() for i in idxs)} tokens/volume -> {tuple(rec.shape)}; "
   "idx_to_fhat == quantize")

cfg = V.GenConfig3D(scales=SCALES, vocab=tok.codebook_size, cvae=32, dim=64, depth=2, heads=4, dropout=0.0,
                    global_max=4, cond_dim=11, grad_ckpt=False)
model = V.VAR3D(cfg)
guide = V.VAR3D(cfg)                              # stands in for the weaker snapshot (autoguidance)
ok(f"tiny VAR3D: {model.num_params() / 1e3:.0f}k params, {model.L} tokens (padded {model.Lp}), "
   f"prefix pad {model.prefix_pad}")

# ---- 3. attention mask: block-sparse structure ------------------------------------------------------------------
dense = create_mask(model.mask_mod(), None, None, model.Lp, model.Lp, device="cpu")[0, 0]
real = model.g_pad == 0
assert not dense[real][:, ~real].any(), "a real token attends to padding"
assert not dense[real][:, real].logical_and(
    (model.g_lv[None, real] > model.g_lv[real, None])).any(), "a token attends to a finer scale"
# fine-scale (tiled) query tiles: all 64 queries of a tile see the same keys, and every tiled key tile is
# fully visible or fully masked (the prefix blocks are dense block-causal, with partial blocks at scale borders)
nb, tiled_blk = model.Lp // 64, model.g_tiled.view(-1, 64)[:, 0].bool()
blocks = dense.view(nb, 64, nb, 64).transpose(1, 2)                       # [q block, k block, 64, 64]
fine = blocks[tiled_blk]
assert bool((fine == fine[:, :, :1]).all()), "queries of one tile see different keys"
fk = fine[:, tiled_blk].flatten(2)
full, empty = fk.all(-1), ~fk.any(-1)
assert bool((full | empty).all()), "partially visible fine-scale tile"
ok(f"mask: block-causal, no padding keys; fine-scale tile pairs {int(full.sum())} full / {int(empty.sum())} "
   f"empty / 0 partial ({dense[real][:, real].float().mean():.1%} of real entries visible)")

# ---- 4. FlexAttention on CPU, or dense fallback ------------------------------------------------------------------
def dense_flex(q, k, v, block_mask=None, kernel_options=None):
    m = create_mask(block_mask.mask_mod, None, None, q.shape[2], k.shape[2], device=q.device)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=m)


inputs = tok.var_inputs(idxs)
cond = torch.zeros(2, 11)
_orig_cbm, _compiled_flex = V.create_block_mask, V._flex


def use(fn, compile_mask):
    """switch the attention kernel used by var3d.Block3D (and how block masks are built)."""
    V._flex = fn
    V.create_block_mask = _orig_cbm if compile_mask else (lambda *a, **kw: _orig_cbm(*a, **{**kw, "_compile": False}))
    for m in (model, guide):
        m._masks = {}


def fwd():
    with torch.no_grad():
        return model.eval()(inputs, cond)


try:                                   # the real path (as on GPU)
    ref = fwd()
    backend, train_backend = "FlexAttention (torch.compile, CPU)", None
except Exception as e:  # noqa: BLE001
    print(f"[info] compiled FlexAttention unavailable on this CPU setup ({type(e).__name__}: "
          f"{str(e).splitlines()[0][:80]})", flush=True)
    use(V.flex_attention, False)       # eager FlexAttention: forward only on CPU (no backward)
    ref = fwd()
    use(dense_flex, False)             # dense boolean mask from the same mask_mod + SDPA
    err = (fwd() - ref).abs().max().item()
    assert err < 1e-4, err
    ok(f"eager FlexAttention (block mask) == dense-mask SDPA (max |diff| {err:.1e})")
    backend = "eager FlexAttention (forward / generation), dense-mask SDPA (backward; no CPU flex backward)"
    train_backend = dense_flex
ok(f"attention backend: {backend}")

# ---- 5. teacher-forced training step ------------------------------------------------------------------------------
if train_backend is not None:
    use(train_backend, False)
model.train()
logits = model(inputs, cond)
loss = F.cross_entropy(logits.float().flatten(0, 1), model.targets(idxs).flatten(), label_smoothing=0.1)
loss.backward()
assert logits.shape == (2, model.L, cfg.vocab) and torch.isfinite(loss)
assert all(p.grad is not None for p in model.blocks.parameters())
ok(f"teacher-forced pass over all {len(SCALES)} scales: logits {tuple(logits.shape)}, loss {loss.item():.3f} "
   f"(ln 1000 = 6.908), backward ok")
model.zero_grad(set_to_none=True)
model.eval()
if train_backend is not None:
    use(V.flex_attention, False)

# ---- 6. KV-cached generation (+ autoguidance) and consistency with teacher forcing -------------------------------
step_logits = []
_orig_step = V.VAR3D._step


def recording_step(self, *a, **kw):
    out = _orig_step(self, *a, **kw)
    if self is model:
        step_logits.append(out)
    return out


V.VAR3D._step = recording_step
g = torch.Generator().manual_seed(0)
gen = model.generate(tok, 2, temperature=1.0, top_k=600, top_p=0.95, generator=g, guide=guide, w=2.0)
V.VAR3D._step = _orig_step
assert [tuple(i.shape[1:]) for i in gen] == [(s[0], s[1], s[1]) for s in SCALES]
with torch.no_grad():
    tf = model(tok.var_inputs(gen), None)
    vol = tok.decode_idx(gen)
err = (torch.cat(step_logits, 1) - tf.float()).abs().max().item()
assert err < 1e-3, err
ok(f"generate (KV cache, top-k 600 / top-p 0.95, autoguidance w=2): {len(gen)} steps -> volume {tuple(vol.shape)}; "
   f"cached logits == teacher-forced logits (max |diff| {err:.1e})")
print(f"smoke test passed in {time.time() - t_start:.1f} s (CPU, torch {torch.__version__})")
