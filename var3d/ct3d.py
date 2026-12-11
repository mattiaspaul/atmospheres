# Copyright (C) 2026 Mattias Heinrich (University of Luebeck)
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VAR3D-Commercial
#
# This file is part of VAR3D and is dual-licensed: you may use it under the terms of the GNU Affero General
# Public License v3.0 (see LICENSE) or under a separate commercial licence (see LICENSE-COMMERCIAL.md).

"""
3D abdominal CT volumes for the tokeniser and the generator.

Pack once (CPU): native resolution, windowed uint8 ([-150, 350] HU), canonical RAS orientation, cropped to the
pancreas centroid +-210 mm in-plane and +-100 mm in z (room for rotations, tilts, shifts and zoom):
    python -m var3d.ct3d build tcia msd msdts amos     -> $VAR3D_CACHE/ct3d/<source>/<sid>.npy + <source>.pt (meta)
Sources (expected below $VAR3D_DATA, default ./data; see README):
    tcia   TCIA Pancreas-CT as NIfTI: Pancreas-CT/PANCREAS_<id>_ct.nii.gz + PANCREAS_<id>_mask.nii.gz (81 patients;
           a fixed patient split leaves 16 for validation)
    msd    MSD Task07 Pancreas, labelled training scans: Task07_Pancreas/imagesTr + labelsTr
    msdts  MSD Task07 Pancreas test scans (Task07_Pancreas/imagesTs) with pancreas segmentations that the user has
           to provide in Task07_Pancreas/predTs (we used nnU-Net predictions); only needed to centre the crops
    amos   AMOS22 CT (amos22/imagesTr + labelsTr, ids < 500), contrast-enhanced scans only (aorta >= 120 HU)

Sampling: the output grid is 64 x 256 x 256 voxels at 2 x 1 x 1 mm (128 x 256 x 256 mm) around the pancreas centroid,
displayed radiologically (rows anterior->posterior, columns patient right->left), slices inferior->superior.
Workers draw 3D affine / intensity augmentation parameters and cut the needed native-resolution block; the GPU
resamples it with grid_sample (trilinear) -> fast enough for online augmentation of whole volumes.
Tensor layout: [B, 1, D=64 (z), H=256 (rows), W=256 (cols)].
cond (COND3D_NAMES): normalised augmentation parameters (0 = identity) + one-hot domain (tcia = all zero). The
generator sees cond during training and is sampled with cond = 0 (identity pose, TCIA domain), i.e.
non-leaking augmentation conditioning.
"""
import os
import re
import sys
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

DATA_DIR = Path(os.environ.get("VAR3D_DATA", "data"))
CACHE_DIR = Path(os.environ.get("VAR3D_CACHE", "cache"))
HU_MIN, HU_MAX = -150.0, 350.0
GRID = (64, 256, 256)            # D, H, W voxels
SPACING = (2.0, 1.0, 1.0)        # mm (z, row, col)
XY_MARGIN, Z_MARGIN = 210.0, 100.0
PACK_DIR = CACHE_DIR / "ct3d"
MSD_ROOT = DATA_DIR / "Task07_Pancreas"
MSD_TS_LABELS = MSD_ROOT / "predTs"   # user-provided pancreas segmentations for the unlabelled test scans
DOMAINS = ("tcia", "amos", "msd")
COND3D_NAMES = ("dx", "dy", "dz", "rot", "tilt_x", "tilt_y", "zoom", "contrast", "bright", "dom_amos", "dom_msd")
COND3D_DIM = len(COND3D_NAMES)


def subject_split(subjects, val_frac, seed=0):
    """Deterministic split by subject (patient) so no subject appears in both splits."""
    uniq = torch.unique(subjects)
    g = torch.Generator().manual_seed(seed)
    val_ids = uniq[torch.randperm(len(uniq), generator=g)[: max(1, round(len(uniq) * val_frac))]]
    return torch.isin(subjects, val_ids).to(torch.uint8)


def cases(source):
    """yield (sid, ct_path, label_path, pancreas_label or None (= label > 0))"""
    if source == "tcia":
        for ct in sorted((DATA_DIR / "Pancreas-CT").glob("PANCREAS*_ct.nii.gz")):
            seg = ct.with_name(ct.name.replace("_ct", "_mask"))
            if seg.exists():
                yield int(re.search(r"(\d+)", ct.name).group(1)), ct, seg, None
    elif source == "amos":
        for ct in sorted((DATA_DIR / "amos22" / "imagesTr").glob("amos_*.nii.gz")):
            i = int(re.search(r"(\d+)", ct.name).group(1))
            if i < 500:
                yield i, ct, DATA_DIR / "amos22" / "labelsTr" / ct.name, 10
    elif source in ("msd", "msdts"):   # msd: labelled imagesTr; msdts: imagesTs with nnU-Net v1 predictions
        sub, labdir = ("imagesTr", MSD_ROOT / "labelsTr") if source == "msd" else ("imagesTs", MSD_TS_LABELS)
        for ct in sorted((MSD_ROOT / sub).glob("pancreas_*.nii.gz")):
            if ct.name.startswith("._"):
                continue
            lab = labdir / ct.name.replace("_0000", "")
            if lab.exists():
                yield int(re.search(r"(\d+)", ct.name).group(1)), ct, lab, None
    else:
        raise ValueError(source)


def _pack_case(args):
    source, sid, ct, seg, label = args
    im, sg = nib.as_closest_canonical(nib.load(ct)), nib.as_closest_canonical(nib.load(seg))
    vol = np.asarray(im.dataobj, dtype=np.float32)
    lab = np.asarray(sg.dataobj)
    msk = lab > 0 if label is None else lab == label
    if not msk.any() or vol.shape != lab.shape:
        return None, f"{ct.name}: no pancreas / shape mismatch"
    meta = {}
    if source == "amos":
        meta["aorta_hu"] = float(vol[lab == 8].mean()) if (lab == 8).any() else float("nan")
        if not meta["aorta_hu"] >= 120:
            return None, f"{ct.name}: aorta {meta['aorta_hu']:.0f} HU (non-contrast, skipped)"
    sp = np.abs(np.asarray(im.header.get_zooms()[:3], dtype=np.float64))
    c = np.argwhere(msk).mean(0) * sp
    lo = np.maximum(np.floor((c - [XY_MARGIN, XY_MARGIN, Z_MARGIN]) / sp), 0).astype(int)
    hi = np.minimum(np.ceil((c + [XY_MARGIN, XY_MARGIN, Z_MARGIN]) / sp) + 1, vol.shape).astype(int)
    v8 = ((np.clip(vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], HU_MIN, HU_MAX) - HU_MIN)
          / (HU_MAX - HU_MIN) * 255).round().astype(np.uint8)
    out = PACK_DIR / source / f"{sid:04d}.npy"
    np.save(out, np.ascontiguousarray(v8))
    meta.update(sid=sid, file=str(out), spacing=sp.tolist(), centroid=(c - lo * sp).tolist(), shape=list(v8.shape),
                source=source, ts="imagesTs" in str(ct))
    return meta, f"{ct.name}: sp {np.round(sp, 2)} -> {v8.shape}"


def build(source, workers=16):
    (PACK_DIR / source).mkdir(parents=True, exist_ok=True)
    jobs = [(source, sid, ct, seg, lab) for sid, ct, seg, lab in cases(source)]
    metas = []
    with Pool(workers) as p:
        for m, msg in p.imap(_pack_case, jobs):
            print(msg, flush=True)
            if m is not None:
                metas.append(m)
    torch.save({"cases": metas, "window": (HU_MIN, HU_MAX)}, PACK_DIR / f"{source}.pt")
    gb = sum(np.prod(m["shape"]) for m in metas) / 1e9
    print(f"{source}: {len(metas)} volumes, {gb:.1f} GB uint8 -> {PACK_DIR / source}", flush=True)


@dataclass
class Aug3D:
    shift_mm: float = 16.0
    shift_z_mm: float = 8.0
    rot_deg: float = 15.0
    tilt_deg: float = 10.0
    zoom: float = 0.10
    contrast: float = 0.10
    bright: float = 0.05
    p_identity: float = 0.25


IDENTITY = Aug3D(0, 0, 0, 0, 0, 0, 0, 1.0)


def _rot(rot, tx, ty):
    cz, sz, cx, sx, cy, sy = np.cos(rot), np.sin(rot), np.cos(tx), np.sin(tx), np.cos(ty), np.sin(ty)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    return Rz @ Rx @ Ry


class VolumeSampler(torch.utils.data.Dataset):
    """Random augmented (sub-)volumes. Item = dict(block uint8 [X,Y,Z] native, A [3,4] mapping output index
    (d, h, w, 1) -> block voxel (x, y, z), patch shape, intensity (con, bri), cond). Index ignored when random=True;
    with random=False item i is case i, identity geometry, full grid (validation)."""

    def __init__(self, source, split="train", aug: Aug3D = None, patch=GRID, random=True, val_frac=0.2,
                 length=10 ** 9, max_z_mm=3.0):
        d = torch.load(PACK_DIR / f"{source}.pt", weights_only=False)
        cs = [c for c in d["cases"] if c["spacing"][2] <= max_z_mm]   # drop thick-slice scans (MSD: up to 7.5 mm)
        if source == "tcia":
            ids = torch.tensor([c["sid"] for c in cs])
            val = set(ids[subject_split(ids, val_frac) == 1].tolist())
            cs = [c for c in cs if (c["sid"] in val) == (split == "val")]
        elif split == "val":
            cs = []
        self.cases, self.aug, self.patch, self.random = cs, aug or Aug3D(), tuple(patch), random
        self.length = length if random else len(cs)
        self.dom = np.array([source == "amos", source in ("msd", "msdts")], dtype=np.float32)

    def __len__(self):
        return self.length

    def item(self, c, rng):
        a = self.aug if self.random else IDENTITY
        sp = np.asarray(c["spacing"])
        aug_on = self.random and rng.random() >= a.p_identity
        u = (lambda r: rng.uniform(-r, r)) if aug_on else (lambda r: 0.0)
        dx, dy, dz = u(a.shift_mm), u(a.shift_mm), u(a.shift_z_mm)
        rot, tx, ty = np.deg2rad(u(a.rot_deg)), np.deg2rad(u(a.tilt_deg)), np.deg2rad(u(a.tilt_deg))
        zoom, con, bri = 1 + u(a.zoom), 1 + u(a.contrast), u(a.bright)
        R = _rot(rot, tx, ty)
        # output axes in world mm: w (cols) -> -x, h (rows) -> -y, d (slices) -> +z
        E = np.stack([R @ [0, 0, 1.0], R @ [0, -1.0, 0], R @ [-1.0, 0, 0]], 1) * zoom   # [3 world, 3 (d,h,w)]
        # random sub-window of the full grid (patch training)
        off = [int(rng.integers(0, g - p + 1)) if self.random else (g - p) // 2 for g, p in zip(GRID, self.patch)]
        # world(idx) = ctr + E @ ((idx + off + 0.5) * spacing - extent / 2)
        S = np.diag(SPACING)
        t0 = (np.asarray(off) + 0.5) * SPACING - np.asarray(GRID) * SPACING / 2
        ctr = np.asarray(c["centroid"]) + [dx, dy, dz]
        Aw = np.concatenate([E @ S, (ctr + E @ t0)[:, None]], 1)          # [3, 4] idx -> world mm
        Av = Aw / sp[:, None]                                               # -> native voxel (x, y, z)
        corners = np.array([[i, j, k, 1] for i in (0, self.patch[0] - 1) for j in (0, self.patch[1] - 1)
                            for k in (0, self.patch[2] - 1)]) @ Av.T
        shp = np.asarray(c["shape"])
        lo = np.clip(np.floor(corners.min(0)).astype(int) - 1, 0, shp)
        hi = np.clip(np.ceil(corners.max(0)).astype(int) + 2, 0, shp)
        hi = np.maximum(hi, lo + 1)
        vol = np.load(c["file"], mmap_mode="r")
        block = np.ascontiguousarray(vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
        Av[:, 3] -= lo
        cond = np.array([dx / max(a.shift_mm, 1e-6), dy / max(a.shift_mm, 1e-6), dz / max(a.shift_z_mm, 1e-6),
                         np.rad2deg(rot) / max(a.rot_deg, 1e-6), np.rad2deg(tx) / max(a.tilt_deg, 1e-6),
                         np.rad2deg(ty) / max(a.tilt_deg, 1e-6), (zoom - 1) / max(a.zoom, 1e-6),
                         (con - 1) / max(a.contrast, 1e-6), bri / max(a.bright, 1e-6), *self.dom], dtype=np.float32)
        return dict(block=torch.from_numpy(block), A=torch.from_numpy(Av.astype(np.float32)),
                    inten=torch.tensor([con, bri]), cond=torch.from_numpy(cond), sid=c["sid"])

    def __getitem__(self, i):
        if not self.random:
            return self.item(self.cases[i], None)
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else -1
        if getattr(self, "_wid", None) != wid:
            self._rng, self._wid = np.random.default_rng((torch.initial_seed() + wid + 1) % 2 ** 32), wid
        p = np.array([c["shape"][2] for c in self.cases], dtype=np.float64) * 0 + 1   # uniform over cases
        return self.item(self.cases[self._rng.choice(len(self.cases), p=p / p.sum())], self._rng)


_IDX_CACHE = {}


def resample(items, patch, device="cuda"):
    """GPU trilinear resampling of a list of sampler items -> float [B, 1, D, H, W] in [0, 1], cond [B, C]."""
    key = (tuple(patch), device)
    if key not in _IDX_CACHE:
        d, h, w = (torch.arange(n, device=device, dtype=torch.float32) for n in patch)
        D, H, W = torch.meshgrid(d, h, w, indexing="ij")
        _IDX_CACHE[key] = torch.stack([D, H, W, torch.ones_like(D)], -1)        # [D, H, W, 4]
    idx = _IDX_CACHE[key]
    out = []
    for it in items:
        blk = it["block"].to(device, non_blocking=True).float()
        v = idx @ it["A"].to(device).T                                          # [D, H, W, 3] block voxel (x, y, z)
        n = torch.tensor(blk.shape, device=device, dtype=torch.float32)
        g = 2 * v / (n - 1).clamp(min=1) - 1                                    # align_corners=True
        # grid_sample input [1, 1, X, Y, Z] -> grid last dim ordered (Z, Y, X)
        s = F.grid_sample(blk[None, None], g.flip(-1)[None], mode="bilinear", padding_mode="zeros",
                          align_corners=True)[0]
        con, bri = it["inten"].tolist()
        s = s / 255.0
        if con != 1 or bri != 0:
            s = ((s - 0.5) * con + 0.5 + bri).clamp(0, 1)
        out.append(s)
    return torch.stack(out), torch.stack([it["cond"] for it in items]).to(device)


def _collate(x):
    return x


class VolumeStream:
    """Infinite augmented batches from several sources with fixed shares, e.g. {"tcia": .4, "amos": .2, "msd": .4}."""

    def __init__(self, shares, bs, patch=GRID, aug: Aug3D = None, workers=12):
        self.parts, self.patch = [], tuple(patch)
        tot = sum(shares.values())
        raw = {k: bs * v / tot for k, v in shares.items()}
        ns = {k: int(v) for k, v in raw.items()}                       # largest remainder: sum(ns) == bs
        for k in sorted(raw, key=lambda k: raw[k] - ns[k], reverse=True)[:bs - sum(ns.values())]:
            ns[k] += 1
        for src, share in shares.items():
            n = ns[src]
            if n:
                dl = torch.utils.data.DataLoader(VolumeSampler(src, "train", aug, patch), batch_size=n,
                                                 num_workers=max(1, round(workers * share)), collate_fn=_collate,
                                                 persistent_workers=True, prefetch_factor=4,
                                                 worker_init_fn=lambda _: torch.set_num_threads(1))
                self.parts.append(iter(dl))

    def next(self, device="cuda"):
        items = [it for p in self.parts for it in next(p)]
        return resample(items, self.patch, device)


def val_volumes(device="cuda"):
    """The 16 TCIA validation patients: centred identity volumes on the full grid, float [16, 1, 64, 256, 256]."""
    s = VolumeSampler("tcia", "val", random=False)
    return resample([s[i] for i in range(len(s))], GRID, device)[0]


if __name__ == "__main__":
    if sys.argv[1] == "build":
        for src in sys.argv[2:]:
            build(src)
