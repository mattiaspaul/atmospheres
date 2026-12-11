# Paper configuration

Hyper-parameters of the models reported in the paper. Script defaults already match these values unless a flag is
listed under "command". GPU times are for one NVIDIA A40 (48 GB).

## Data and volume grid

| | |
|---|---|
| volume grid | 64 x 256 x 256 voxels (z, rows, cols) at 2 x 1 x 1 mm = 128 x 256 x 256 mm, centred on the pancreas |
| intensities | HU window [-150, 350] mapped to [0, 1] |
| sources | TCIA Pancreas-CT (65 train / 16 val patients), MSD Task07 Pancreas (imagesTr + imagesTs), AMOS22 CT (contrast-enhanced subset, aorta >= 120 HU) |
| exclusion | slice spacing > 3 mm |
| augmentation (`ct3d.Aug3D`) | shift +-16 mm (xy) / +-8 mm (z), rotation +-15 deg, tilts +-10 deg, zoom +-10 %, contrast +-10 %, brightness +-5 %; 25 % of samples unaugmented |
| conditioning vector | 11-D: 9 normalised augmentation parameters + 2 domain flags (AMOS, MSD); TCIA identity = all zeros |

## Stage 1: tokeniser (`var3d/tokenizer3d.py`, `scripts/train_tokenizer.py`)

| | |
|---|---|
| Haar stem | lossless 2x2x2 orthonormal Haar, 1 -> 8 channels |
| encoder | 3 levels, 64 / 128 / 256 channels, 2 residual blocks each, strides (2,2,2) then (1,2,2), 2 mid blocks; 15.9M params |
| latent | 256 x 16 x 32 x 32 |
| FSQ | 256 -> 4 dims, levels (8, 5, 5, 5) = 1000 codes (10 bit), straight-through rounding |
| scales (z, y, x) | (1,1,1) (1,2,2) (2,3,3) (2,4,4) (3,6,6) (4,8,8) (6,12,12) (8,16,16) (12,24,24) (16,32,32); 26,627 tokens |
| phi | 4 shared 3^3 convolutions, phi(h) = 0.5 h + 0.5 conv(h); groups scales {1-3}, {4-5}, {6-7}, {8-10}; 7.1M params |
| decoder | mirrored, 3 residual blocks per level, nearest upsampling + conv, inverse Haar; 25.6M params (48.6M total) |
| loss | L1 + 1.0 x 2.5D LPIPS (VGG) + adaptive-weight hinge GAN (projected DINOv2-S discriminator, max weight 1) |
| slices per volume (ax / cor / sag) | 2 / 1 / 1 |
| training | 40k steps, batch 4 sub-volumes of 64 x 128 x 128, Adam lr 1e-4, betas (0.5, 0.9), GAN from step 10k; checkpoint with best validation rFID |
| data shares | `tcia:0.5,msd:0.5` for the first 8k steps, then `tcia:0.5,msd:0.25,msdts:0.25` (script default) |
| command | `python scripts/train_tokenizer.py --out runs/tokenizer --compile --no-checkpoint` (speed only; peak 7.7 GB, ~0.3 s/it) |

Widened decoder (optional, same tokens): 96 / 192 / 384 channels (56.3M params), function-preserving initialisation,
encoder / FSQ / phi frozen, discriminator initialised from stage 1, GAN from step 0 with max adaptive weight 2, 20k steps:

```
python scripts/train_tokenizer.py --init-tok runs/tokenizer/best.pt --widen-dec 96 192 384 --decoder-only \
    --init-disc --disc-start 0 --disc-max 2.0 --steps 20000 --out runs/tokenizer_widedec
```

## Token pool (`scripts/encode_tokens.py`)

| | |
|---|---|
| size | 16,000 augmented full-grid volumes (int16 tokens, < 1 GB) + 16 TCIA validation volumes |
| shares | `tcia:0.35,msd:0.3,msdts:0.2,amos:0.15` |

## Stage 2: VAR3D (`var3d/var3d.py`, `scripts/train_var3d.py`)

| | |
|---|---|
| transformer | pre-norm, width 768, 11 layers, 12 heads, MLP ratio 4, dropout 0.1; 79.5M params |
| positions | scale-aware 3D RoPE (base 100) on token-cell centres in finest-grid units + learned scale embedding |
| conditioning | 2-layer MLP on the 11-D vector, added to every token; sampling with c = 0 |
| attention | global block-causal prefix: scales 1-7 (xy <= 12, 1,283 tokens, padded to 1,344); scales 8-10: 4^3-token tiles, 3^3-tile local window + overlapping coarser fine-scale tiles; block size 64 (FlexAttention) |
| loss | 1000-class cross-entropy over all tokens of all scales, label smoothing 0.1 |
| optimiser | AdamW, lr 1e-4, betas (0.9, 0.95), weight decay 0.05 (matrices only), 1k warm-up steps + cosine decay, grad clip 2, bf16 autocast |
| training | 20k steps, batch 4, activation checkpointing; ~3 s/it, peak 9.7 GB (17 h; global attention: 34 h) |
| snapshots | every 2.5k steps; the 10k-step snapshot is the autoguidance "bad" model |

## Sampling (`scripts/sample.py`)

| | |
|---|---|
| steps | 10 (one per scale), KV cache |
| filtering | top-k 600, top-p 0.95, temperature 1.0 |
| autoguidance | logits l = l_bad + w (l_final - l_bad), l_bad from the 10k-step snapshot, w = 2 |
| time | 0.74 s per volume with autoguidance, 0.50-0.63 s without (batch 1, including decoding) |
