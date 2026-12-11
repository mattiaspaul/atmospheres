# Copyright (C) 2026 Mattias Heinrich (University of Luebeck)
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VAR3D-Commercial
#
# This file is part of VAR3D and is dual-licensed: you may use it under the terms of the GNU Affero General
# Public License v3.0 (see LICENSE) or under a separate commercial licence (see LICENSE-COMMERCIAL.md).

"""
Stage 2: train VAR3D (var3d/var3d.py) on a pre-encoded token pool (scripts/encode_tokens.py).
  python scripts/train_var3d.py --tokens runs/tokenizer/pool.pt --out runs/var3d
  multi-GPU: torchrun --nproc_per_node N scripts/train_var3d.py ...   (--bs is the per-GPU batch)
Recipe: AdamW (0.9, 0.95), wd 0.05 (matrices only), linear warm-up + cosine decay, grad clip 2, bf16 autocast,
cross-entropy over all tokens of all scales with label smoothing 0.1, one teacher-forced pass per batch.
Non-leaking augmentation conditioning from the pool (sampling with cond = 0 = centred TCIA-like volume).
Every --eval-every steps: validation CE on the 16 TCIA validation volumes, 4 samples (mid axial / coronal slices
-> samples_<step>.png) and last.pt; model-only snapshots model_<step>.pt every --snapshot-every steps (the 10k-step
snapshot is the 'bad' model for autoguidance).
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision.utils import save_image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from var3d.tokenizer3d import load_tokenizer3d  # noqa: E402
from var3d.var3d import VAR3D, GenConfig3D  # noqa: E402


def preview(tok, idxs):
    """mid axial + mid coronal slices of the decoded samples for a quick visual check."""
    vol = tok.decode_idx(idxs).float().clamp(0, 1)                                              # [n,1,D,H,W]
    D, H = vol.shape[2], vol.shape[3]
    ax = vol[:, :, D // 2]                                                                       # [n,1,H,W]
    co = F.interpolate(vol[:, :, :, H // 2], size=(2 * D, vol.shape[-1]), mode="bilinear").flip(2)
    co = F.pad(co, (0, 0, 0, ax.shape[2] - co.shape[2]))
    return torch.cat([ax, co], 0)


@torch.no_grad()
def val_loss(model, tok, val, val_cond):
    model.eval()
    out = []
    for i in range(len(val[0])):
        idxs = [v[i:i + 1].cuda().long() for v in val]
        c = val_cond[i:i + 1].cuda().float() if model.cond is not None else None
        with torch.autocast("cuda", torch.bfloat16):
            logits = model(tok.var_inputs(idxs), c)
            out.append(F.cross_entropy(logits.float().flatten(0, 1), model.targets(idxs).flatten()).item())
    model.train()
    return sum(out) / len(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--depth", type=int, default=11)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--label-smooth", type=float, default=0.1)
    ap.add_argument("--no-grad-ckpt", action="store_true", help="no activation checkpointing (faster, more memory)")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--snapshot-every", type=int, default=2500)
    ap.add_argument("--resume", default="")
    ap.add_argument("--init", default="", help="fine-tune: load model weights only (fresh optimiser / schedule)")
    ap.add_argument("--global-max", type=int, default=12,
                    help="scales with xy <= this form the global prefix (>= 32: global attention everywhere)")
    a = ap.parse_args()
    # multi-GPU (torchrun --nproc_per_node N): --bs is the per-GPU batch; eval / sampling / checkpoints on rank 0
    ddp = "LOCAL_RANK" in os.environ
    rank = int(os.environ.get("RANK", 0))
    if ddp:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
    torch.manual_seed(1234 + rank)
    main0 = rank == 0
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True

    T = torch.load(a.tokens, weights_only=False)
    tok = load_tokenizer3d(T["tok"])
    train = [t.pin_memory() for t in T["train"]]
    cond = T["train_cond"].float()
    cfg = GenConfig3D(scales=tuple(tuple(s) for s in tok.scales), vocab=T["codebook_size"], cvae=tok.config.emb_dim,
                      dim=a.dim, depth=a.depth, heads=a.heads, dropout=a.dropout, cond_dim=cond.shape[1],
                      grad_ckpt=not a.no_grad_ckpt, global_max=a.global_max)
    model = VAR3D(cfg).cuda()
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) *
                                              0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    step = 0
    if a.init and not a.resume:
        model.load_state_dict(torch.load(a.init, map_location="cuda", weights_only=False)["model"])
        if main0:
            print(f"initialised from {a.init}", flush=True)
    if a.resume:
        ck = torch.load(a.resume, map_location="cuda", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step = ck["step"]
    fwd = DDP(model, device_ids=[torch.cuda.current_device()]) if ddp else model
    world = dist.get_world_size() if ddp else 1
    if main0:
        print(f"VAR3D {model.num_params() / 1e6:.1f}M params | {len(train[0])} train volumes | "
              f"bs {a.bs} x {world} GPU(s) | grad ckpt {cfg.grad_ckpt}", flush=True)
    t0, step0, run = time.time(), step, []
    while step < a.steps:
        sel = torch.randint(0, len(train[0]), (a.bs,))
        idxs = [t[sel].cuda(non_blocking=True).long() for t in train]
        cb = cond[sel].cuda(non_blocking=True)
        with torch.autocast("cuda", torch.bfloat16):
            with torch.no_grad():
                inputs = tok.var_inputs(idxs)            # teacher forcing: inputs of all scales at once
            logits = fwd(inputs, cb)                     # one pass over all 26,627 tokens (block-causal + local mask)
            loss = F.cross_entropy(logits.float().flatten(0, 1), model.targets(idxs).flatten(),
                                   label_smoothing=a.label_smooth)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step(); sched.step()
        run.append(loss.detach())
        step += 1
        if step % 100 == 0 and main0:
            print(f"  [{step}] loss {torch.stack(run[-100:]).mean().item():.4f} | "
                  f"{(time.time() - t0) / (step - step0):.2f} s/it | peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB",
                  flush=True)
        if (step % a.eval_every == 0 or step == a.steps) and not main0:
            run = []
        if (step % a.eval_every == 0 or step == a.steps) and main0:
            vl = val_loss(model, tok, T["val"], T["val_cond"])
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                g = torch.Generator(device="cuda").manual_seed(0)
                ts = time.time()
                s = model.generate(tok, 4, temperature=1.0, top_k=600, top_p=0.95, generator=g)
                t_s = (time.time() - ts) / 4
                save_image(preview(tok, s), out / f"samples_{step:06d}.png", nrow=4)
            model.train()
            print(f"[{step}] {time.time() - t0:.0f}s | train loss {torch.stack(run).mean().item():.4f} | "
                  f"val CE {vl:.4f} | sampling {t_s:.2f} s/volume | "
                  f"lr {sched.get_last_lr()[0]:.2e}", flush=True)
            run = []
            ck = {"model": model.state_dict(), "config": model.config_dict(), "kind": "var", "opt": opt.state_dict(),
                  "sched": sched.state_dict(), "step": step, "tokens": a.tokens, "tok": T["tok"]}
            torch.save(ck, out / "last.pt")
            if step % a.snapshot_every == 0:
                torch.save({k: ck[k] for k in ("model", "config", "kind", "step", "tok")}, out / f"model_{step:06d}.pt")
        if ddp and (step % a.eval_every == 0 or step == a.steps):
            dist.barrier()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
