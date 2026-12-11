# Copyright (C) 2026 Mattias Heinrich (University of Luebeck)
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VAR3D-Commercial
#
# This file is part of VAR3D and is dual-licensed: you may use it under the terms of the GNU Affero General
# Public License v3.0 (see LICENSE) or under a separate commercial licence (see LICENSE-COMMERCIAL.md).

"""
Stage 1: train the multi-scale residual FSQ tokeniser (var3d/tokenizer3d.py) on online 3D-affine augmented CT
volumes (var3d/ct3d.py).
  python scripts/train_tokenizer.py --out runs/tokenizer
  widened decoder (encoder / FSQ / phi frozen, tokens unchanged):
  python scripts/train_tokenizer.py --init-tok runs/tokenizer/best.pt --widen-dec 96 192 384 --decoder-only \
      --init-disc --disc-start 0 --disc-max 2.0 --steps 20000 --out runs/tokenizer_widedec
Loss: L1 + 2.5D LPIPS (VGG) on random axial / coronal / sagittal slices; from --disc-start on a hinge GAN loss with a
projected discriminator on frozen DINOv2-S features of the same slices (adaptive weight, Esser et al. 2021).
Validation every --eval-every steps on the 16 TCIA validation volumes (centred, full grid): 3D PSNR, axial LPIPS,
axial-slice rFID, codes used per scale; best.pt = lowest rFID.
"""
import argparse
import dataclasses
import sys
import time
from pathlib import Path

import lpips
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from var3d import metrics as M  # noqa: E402
from var3d.ct3d import VolumeStream, val_volumes  # noqa: E402
from var3d.dino_disc import DinoDiscriminator  # noqa: E402
from var3d.tokenizer3d import FSQTokenizer3D, Tok3DConfig, widen_decoder  # noqa: E402


def slices25d(x, y, n_ax=4, n_co=2, n_sa=2, gen=None):
    """Matching random slices of x, y [B,1,D,H,W] (D at 2 mm): axial [H,W]; coronal / sagittal [D,*] upsampled
    to 1 mm in z. Returns two lists of [N,1,h,w] tensors (one entry per plane)."""
    B, _, D, H, W = x.shape
    out_x, out_y = [], []
    k = torch.randint(0, D, (n_ax,), generator=gen).tolist()
    out_x.append(x[:, :, k].transpose(1, 2).reshape(-1, 1, H, W)); out_y.append(y[:, :, k].transpose(1, 2).reshape(-1, 1, H, W))
    for dim, n, size in ((3, n_co, (2 * D, W)), (4, n_sa, (2 * D, H))):
        k = torch.randint(0, x.shape[dim], (n,), generator=gen)
        sx = x.index_select(dim, k.to(x.device)).movedim(dim, 1).reshape(-1, 1, D, size[1])
        sy = y.index_select(dim, k.to(y.device)).movedim(dim, 1).reshape(-1, 1, D, size[1])
        out_x.append(F.interpolate(sx, size=size, mode="bilinear", align_corners=False))
        out_y.append(F.interpolate(sy, size=size, mode="bilinear", align_corners=False))
    return out_x, out_y


def to_disc(slices, res=224):
    """list of [N,1,h,w] slices (different planes / sizes) -> one [sum N, 1, res, res] batch for the DINO disc."""
    return torch.cat([F.interpolate(s, size=(res, res), mode="bilinear", antialias=True, align_corners=False)
                      for s in slices])


def rgb(x):
    return x.expand(-1, 3, -1, -1) * 2 - 1


def adaptive_weight(nll, g_loss, last_layer, max_w=1.0):
    gn = torch.autograd.grad(nll, last_layer, retain_graph=True)[0].norm()
    gg = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0].norm()
    return (gn / (gg + 1e-4)).clamp(0, max_w).detach()


@torch.no_grad()
def validate(tok, val, real_feats=None):
    tok.eval()
    recs, used = [], [set() for _ in tok.scales]
    with torch.autocast("cuda", torch.bfloat16):
        for i in range(len(val)):
            r, idx = tok(val[i:i + 1])
            recs.append(r.float().clamp(0, 1))
            for k, t in enumerate(idx):
                used[k].update(t.unique().tolist())
    rec = torch.cat(recs)
    psnr = (10 * torch.log10(1 / ((rec - val) ** 2).mean((1, 2, 3, 4)))).mean().item()
    ax_r, ax_x = rec[:, 0].reshape(-1, 1, *val.shape[-2:]), val[:, 0].reshape(-1, 1, *val.shape[-2:])
    _, lp = M.recon_metrics(ax_x[::8], ax_r[::8])
    rfid = M.fid(ax_x, ax_r)
    tok.train()
    return psnr, lp, rfid, [len(u) for u in used], rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shares", default="tcia:0.5,msd:0.25,msdts:0.25",
                    help="sampling shares of the data sources (paper: tcia:0.5,msd:0.5 for the first 8k steps, then this)")
    ap.add_argument("--patch", type=int, nargs=3, default=[64, 128, 128])
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--perceptual", type=float, default=1.0)
    ap.add_argument("--disc-start", type=int, default=10000)
    ap.add_argument("--disc-max", type=float, default=1.0)
    ap.add_argument("--aw-every", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--no-checkpoint", action="store_true", help="no activation checkpointing (faster, more memory)")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--init-tok", default="", help="start from this checkpoint (encoder/decoder/FSQ[/phi])")
    ap.add_argument("--resume", default="")
    ap.add_argument("--widen-dec", type=int, nargs=3, default=None,
                    help="with --init-tok: function-preserving widening of the decoder to these channels")
    ap.add_argument("--decoder-only", action="store_true",
                    help="freeze encoder / FSQ / phi (tokens unchanged); train the decoder only")
    ap.add_argument("--init-disc", action="store_true", help="with --init-tok: also start from its discriminator")
    ap.add_argument("--slices", type=int, nargs=3, default=[2, 1, 1],
                    help="slices per volume (axial, coronal, sagittal) for the 2.5D LPIPS / GAN losses")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    cfg = Tok3DConfig(checkpoint=not a.no_checkpoint)
    if a.init_tok:
        ck0 = torch.load(a.init_tok, map_location="cpu", weights_only=False)
        cfg = dataclasses.replace(Tok3DConfig(**ck0["config"]), checkpoint=not a.no_checkpoint)
        tok = FSQTokenizer3D(cfg)
        tok.load_state_dict(ck0["model"])
        if a.widen_dec:
            old = tok.config.dec_channels
            gs = old[0] // 32                                      # group size of the source decoder (32 groups)
            cfg = dataclasses.replace(cfg, dec_channels=tuple(a.widen_dec), dec_groups=a.widen_dec[0] // gs)
            wide = FSQTokenizer3D(cfg)
            wide.encoder.load_state_dict(tok.encoder.state_dict()); wide.fsq.load_state_dict(tok.fsq.state_dict())
            wide.phi.load_state_dict(tok.phi.state_dict())
            widen_decoder(tok.decoder, wide.decoder)
            print(f"widened decoder {old} -> {tuple(a.widen_dec)} (GroupNorm groups {cfg.dec_groups}): "
                  f"{sum(p.numel() for p in tok.decoder.parameters()) / 1e6:.1f}M -> "
                  f"{sum(p.numel() for p in wide.decoder.parameters()) / 1e6:.1f}M", flush=True)
            tok = wide
    else:
        tok = FSQTokenizer3D(cfg)
    tok = tok.cuda()
    disc = DinoDiscriminator().cuda()
    perc = lpips.LPIPS(net="vgg", verbose=False).cuda().eval().requires_grad_(False)
    if a.compile:
        torch._functorch.config.donated_buffer = False
        for m in (tok.encoder, tok.decoder, perc, disc.dino):
            m.compile()
    if a.decoder_only:
        for m in (tok.encoder, tok.fsq, tok.phi):
            m.requires_grad_(False)
    if a.init_disc and a.init_tok and "disc" in ck0:
        disc.load_state_dict(ck0["disc"])
    opt = torch.optim.Adam([p for p in tok.parameters() if p.requires_grad], lr=a.lr, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(disc.heads.parameters(), lr=a.lr, betas=(0.5, 0.9))
    step = 0
    if a.resume:
        ck = torch.load(a.resume, map_location="cuda", weights_only=False)
        tok.load_state_dict(ck["model"]); disc.load_state_dict(ck["disc"])
        opt.load_state_dict(ck["opt"]); opt_d.load_state_dict(ck["opt_d"]); step = ck["step"]

    shares = {k: float(v) for k, v in (p.split(":") for p in a.shares.split(","))}
    stream = VolumeStream(shares, a.bs, patch=a.patch, workers=a.workers)
    val = val_volumes()
    print(f"tokeniser {sum(p.numel() for p in tok.parameters()) / 1e6:.1f}M, scales {len(tok.scales)}, "
          f"patch {a.patch} x {a.bs}, shares {shares}, val {tuple(val.shape)}", flush=True)
    last = tok.decoder.last_layer
    gan_w = torch.tensor(1.0, device="cuda")
    log, t0, t_data, best = [], time.time(), 0.0, float("inf")
    if a.resume:  # keep the best-so-far rFID (older checkpoints: read it from best.pt next to the resumed one)
        bp = Path(a.resume).with_name("best.pt")
        best = ck.get("best", torch.load(bp, map_location="cpu", weights_only=False)["val"]["rfid"]
                      if bp.exists() else float("inf"))
        log = ck.get("log", [])
        print(f"resumed at step {step}, best rFID so far {best:.2f}", flush=True)
    step0 = step
    while step < a.steps:
        td = time.time()
        x, _ = stream.next()
        t_data += time.time() - td
        gan_on = step >= a.disc_start
        with torch.autocast("cuda", torch.bfloat16):
            if a.decoder_only:
                with torch.no_grad():
                    f_hat, _ = tok.quantize(tok.encoder(x))
                rec = tok.decoder(f_hat).float()
            else:
                rec, _ = tok(x)
                rec = rec.float()
            l1 = (rec - x).abs().mean()
            sx, sr = slices25d(x, rec, *a.slices)
            p = sum(perc(rgb(r), rgb(s)).mean() for s, r in zip(sx, sr)) / len(sx)
            nll = l1 + a.perceptual * p
            loss = nll
            if gan_on:
                disc.heads.requires_grad_(False)
                g_loss = -disc(to_disc(sr)).mean()       # all planes in one DINO batch
                if (step - a.disc_start) % a.aw_every == 0:
                    gan_w = adaptive_weight(nll, g_loss, last, a.disc_max)
                loss = nll + gan_w * g_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if gan_on:
            disc.heads.requires_grad_(True)
            opt_d.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                real, fake = to_disc(sx), to_disc([r.detach() for r in sr])
                o = disc(torch.cat([real, fake]))        # real + fake in one DINO batch
                d_loss = 0.5 * (F.relu(1 - o[:len(real)]).mean() + F.relu(1 + o[len(real):]).mean())
            d_loss.backward()
            opt_d.step()
        step += 1
        if step % 50 == 0:
            el = time.time() - t0
            log.append(dict(step=step, l1=l1.item(), lpips=p.item(), w=gan_w.item(), d=float(gan_on and d_loss.item()),
                            s_per_it=el / (step - step0), data_frac=t_data / el))
            if step % 500 == 0:
                print(f"  [{step}] l1 {l1.item():.4f} lpips25d {p.item():.4f} gan_w {gan_w.item():.3f} | "
                      f"{el / (step - step0):.2f} s/it, data wait {t_data / el:.0%}, "
                      f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            psnr, lp, rfid, used, rec_val = validate(tok, val)
            print(f"[{step}] {time.time() - t0:.0f}s | val PSNR {psnr:.2f} LPIPS(ax) {lp:.4f} rFID(ax, 1024) {rfid:.2f} | "
                  f"codes used per scale {used}", flush=True)
            ck = {"model": tok.state_dict(), "disc": disc.state_dict(), "opt": opt.state_dict(),
                  "opt_d": opt_d.state_dict(), "step": step, "scales": tok.scales, "levels": tok.levels,
                  "config": dataclasses.asdict(cfg), "shares": shares, "patch": a.patch, "log": log,
                  "val": dict(psnr=psnr, lpips=lp, rfid=rfid, used=used), "best": min(best, rfid)}
            torch.save(ck, out / "last.pt")
            torch.save(rec_val[:2, :, ::8].half().cpu(), out / "val_recon_preview.pt")
            if rfid < best:
                best = rfid
                torch.save(ck, out / "best.pt")
                print(f"  -> best.pt (rFID {rfid:.2f})", flush=True)


if __name__ == "__main__":
    main()
