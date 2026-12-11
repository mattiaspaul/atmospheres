# VAR3D: All Scales at Once

Code for the MIDL 2027 submission *"All Scales at Once: Parallel-Trained Next-Scale Prediction for Sub-Second 3D CT
Synthesis"*.

VAR3D adapts visual autoregressive next-scale prediction (VAR) to native 3D CT. A convolutional tokeniser encodes a
64 x 256 x 256 CT volume into a coarse-to-fine pyramid of ten token maps using residual finite scalar quantisation
(FSQ, 10 bit per token, about 33 kB per volume). A transformer then predicts each scale from all coarser ones. All ten
prediction steps are unrolled into one sequence, so a single teacher-forced pass with a block-causal mask trains every
step at once. On the fine scales, attention is restricted to a local 3D neighbourhood of token tiles, which maps
onto a block-sparse FlexAttention kernel. Sampling takes ten passes with a KV cache and generates an abdominal CT
volume in under one second (0.74 s on one A40, including decoding).

This repository is a compact, readable release of the method: the tokeniser, the VAR3D transformer, the data pipeline
and the four scripts used to train and sample. It does not include the baselines or the evaluation code.

![Concept](assets/concept.png)

*(a) Tokeniser: encoder E (hatched: Haar stem) and mirrored decoder D. The latent f is quantised into 10 scales of
residual FSQ tokens; each scale quantises what the coarser ones leave. (b) VAR3D predicts every scale from all coarser
ones. Colours: scale groups 1-3, 4-5, 6-7 and 8-10, each sharing one φ convolution. Scales 1-7 form a dense
block-causal prefix; the fine scales (orange) attend to the prefix and to a local 3D tile window.*

## Method overview

### Stage 1: multi-scale residual FSQ tokeniser ([`var3d/tokenizer3d.py`](var3d/tokenizer3d.py))

* **Input.** CT volume `x` of 64 x 256 x 256 voxels at 2 x 1 x 1 mm. The HU window [-150, 350] is mapped to [0, 1].
* **Haar stem.** A lossless 2x2x2 Haar transform turns each 2^3 block into 8 channels at half resolution, so no
  convolution runs at full resolution (`haar3d` / `ihaar3d`).
* **Encoder.** Three convolutional levels (64, 128 and 256 channels, two residual blocks each, no attention). The
  levels are connected by a strided convolution with stride (2,2,2) and then one with stride (1,2,2). The output is a
  latent `f` of shape 256 x 16 x 32 x 32.
* **FSQ.** Each 256-d latent vector is projected to 4 dimensions, bounded with a scaled tanh and rounded to
  8, 5, 5 and 5 levels. This gives 1,000 codes. Gradients pass through the rounding with the straight-through
  estimator.
* **Residual multi-scale quantisation.** There are K = 10 scales, from 1x1x1 to 16x32x32 tokens, with z : xy = 1 : 2
  (26,627 tokens in total). Scale k quantises the residual left by the coarser scales, downsampled by area averaging:

      r_k   = down_k( f - sum_{j<k} φ_j(up(q_j)) ),   q_k = FSQ(r_k)
      f_hat = sum_k φ_k(up(q_k))                      (decoder input)

  Here `up` is trilinear upsampling to 16x32x32 and φ(h) = 0.5 h + 0.5 Conv3x3x3(h). The scales share four φ
  convolutions in the groups {1-3}, {4-5}, {6-7} and {8-10} (`FSQTokenizer3D.quantize` and `_phi`).
* **Decoder.** It mirrors the encoder (three residual blocks per level, nearest-neighbour upsampling plus a
  convolution) and ends with the inverse Haar transform. The tokeniser has 48.6M parameters in total.
* **Loss.** L1, plus 2.5D LPIPS on random axial, coronal and sagittal slices, plus a hinge GAN loss. The GAN loss uses
  a projected discriminator with trainable heads on frozen DINOv2-S features of the same slices
  ([`var3d/dino_disc.py`](var3d/dino_disc.py)). It has an adaptive weight and is switched on after 10k steps.
* **Widened decoder (optional).** The decoder can be widened 1.5x with a function-preserving initialisation and
  fine-tuned with the tokens frozen (`widen_decoder`). This sharpens fine texture without changing the generator.

### Stage 2: VAR3D next-scale prediction ([`var3d/var3d.py`](var3d/var3d.py))

* **One teacher-forced pass over all scales.** The input for scale k is the accumulated reconstruction of the coarser
  scales, `down_k(sum_{j<k} φ_j(up(q_j)))`, computed by `FSQTokenizer3D.var_inputs`. Scale 1 receives a learned start
  token. The model is trained with 1000-class cross-entropy (label smoothing 0.1) over all 26,627 tokens in a single
  forward pass. A block-causal mask ensures that no token sees a finer scale.
* **Transformer.** Pre-norm, width 768, 11 layers, 12 heads, 79.5M parameters. Each token gets a learned scale
  embedding. Attention uses a *scale-aware 3D RoPE*: positions are token-cell centres in units of the finest grid, so
  tokens of different scales that cover the same anatomy share their phase.
* **Local neighbourhood attention.** The seven coarsest scales (up to 6x12x12, 1,283 tokens) form a *global prefix*
  with full block-causal attention. The three finest scales are reordered into tiles of 4^3 = 64 tokens. A query tile
  attends to the prefix, to the 3^3 same-scale tiles around it (a 12^3-token window, shifted inward at the borders)
  and to those tiles of coarser fine scales that overlap this window. Because every 64-token tile is either fully
  visible or fully masked, the mask is a block-sparse FlexAttention `BlockMask`. It is built from a `mask_mod` over
  per-token index tensors, so the dense 26.6k^2 mask is never materialised (`VAR3D.mask_mod`). Training with local
  attention is 2x faster than with global block-causal attention and reaches a better FID.
* **Conditioning.** Training uses 3D affine and intensity augmentation. To keep augmented poses out of the samples,
  the model is conditioned on an 11-D vector of augmentation parameters and dataset domain (non-leaking
  augmentation). Samples are drawn with `c = 0`: the identity pose and the TCIA domain.

### Sampling (`VAR3D.generate`)

* **Ten passes with a KV cache.** Each step processes only the tokens of its own scale and attends to the cached keys
  and values of all coarser scales, so a whole generation costs one forward pass over the sequence. Logits are
  filtered with top-k 600 and then top-p 0.95, and sampled. The sampled tokens are added to the accumulated
  reconstruction that forms the input of the next scale.
* **Autoguidance.** A weaker snapshot of the same model (10k of 20k training steps) runs alongside with its own KV
  cache. The logits are extrapolated as `l = l_bad + w (l_final - l_bad)` with `w = 2`. This needs no extra
  training.

## Results

From Table 1 of the paper: 64 samples per method, each 64 x 256 x 256 at 2 x 1 x 1 mm.

* **FID**: mean of the axial, coronal and sagittal 2.5D FID against the 16 TCIA validation volumes. In the top block
  it is the mean ± sd over 3 seeds. The reference set is small, so only relative differences are meaningful.
* **plausible**: share of samples whose seven TotalSegmentator organ volumes and gas fraction lie within the range of
  the real crops.
* **NN-NCC**: NCC to the nearest of the 490 training crops after 7-DOF registration, maximum over samples. Unseen
  real patients reach 0.84.
* **s / vol**: seconds per volume including decoding, batch 1, A40.
* **params**: generator + tokeniser (autoencoder).

| Method | params | FID ↓ | plausible ↑ | NN-NCC | s / vol ↓ |
|---|---|---|---|---|---|
| MAISI-v2 (flow, 30 steps) | 180.5 + 20.9M | 116.5 ± 1.9 | 33% | 0.92 | 6.9 |
| Absorbing diffusion (256 steps) | 80.1 + 48.6M | 88.3 ± 1.7 | 36% | 0.88 | 42.6 |
| WDM (DDIM 100) | 60.2M | 103.9 ± 1.3 | 86% | 0.82 | 9.3 |
| **VAR3D** (AG w = 2) | 79.5 + 48.6M | **50.1 ± 1.2** | **95%** | 0.84 | **0.74** |
| *Ablations of VAR3D (20k steps, one seed)* | | | | | |
| global (block-causal) attention | | 56.6 | 91% | | 0.78† |
| local attention, no AG | | 53.9 | 95% | | 0.50–0.63† |
| + AG w = 1.5 / 2 / 3 | | 51.5 / 51.0 / 51.6 | 92 / 95 / 98% | | 0.74 |

† Measured in one run on an otherwise empty A40, 4 volumes after warm-up (global: median; local: range).

![Typical samples](assets/coronal_median_plausible.png)

*Typical samples per method. For each method, the plausible samples closest to its median organ-volume vector are
shown: a coronal slice through both kidney centroids, window [-150, 350] HU. VAR3D is shown with the widened
decoder.*

![Reader studies](assets/reader_studies.png)

*Two blinded reader studies (15 cases per method, 3 raters each). Panels 1–3 show realism, texture and anatomy ratings
(1–5). Panel 4 shows the forced real/synthetic choice split by confidence.*

## Repository layout

```
var3d/
  tokenizer3d.py   Haar stem, encoder / decoder, FSQ, residual multi-scale quantisation, widened decoder
  var3d.py         VAR3D: token order and tiling, block-causal + local mask (FlexAttention), 3D RoPE,
                   teacher-forced forward, KV-cache generation, top-k / top-p, autoguidance
  ct3d.py          CT packing (windowing, cropping around the pancreas), online 3D affine augmentation,
                   conditioning vector, patient split, validation volumes
  dino_disc.py     projected discriminator on frozen DINOv2-S features (tokeniser GAN loss)
  metrics.py       PSNR / LPIPS / rFID used for tokeniser validation
scripts/
  train_tokenizer.py   stage 1 (and the optional widened decoder)
  encode_tokens.py     encode a pool of augmented volumes into tokens + conditioning vectors
  train_var3d.py       stage 2
  sample.py            sample volumes and save them as NIfTI
tests/smoke_test.py    CPU smoke test with tiny models (no data, no weights)
CONFIG.md              all paper hyper-parameters
assets/                figures for this README
```

## Usage

### Requirements

```
pip install -r requirements.txt
```

Training and sampling need a CUDA GPU; the paper used a single 48 GB A40. Peak memory is about 8 GB for the tokeniser
and 10 GB for VAR3D at batch size 4. FlexAttention requires PyTorch >= 2.5. The discriminator loads
`facebook/dinov2-small` from the Hugging Face cache in offline mode. For the first download, run with
`HF_HUB_OFFLINE=0`.

### Data

The data are **not** included. Download them yourself under their respective licences:

* [TCIA Pancreas-CT](https://www.cancerimagingarchive.net/collection/pancreas-ct/), converted to NIfTI as
  `Pancreas-CT/PANCREAS_<id>_ct.nii.gz` with labels as `PANCREAS_<id>_mask.nii.gz`.
* [Medical Segmentation Decathlon](http://medicaldecathlon.com/) Task07 Pancreas, as
  `Task07_Pancreas/{imagesTr,labelsTr,imagesTs}`. Pancreas masks are only used to centre the crops. For the
  unlabelled `imagesTs` scans (source `msdts`), supply your own pancreas segmentations in `Task07_Pancreas/predTs`
  (we used nnU-Net predictions). Otherwise, drop `msdts` from the `--shares` arguments.
* [AMOS22](https://amos22.grand-challenge.org/) CT, as `amos22/{imagesTr,labelsTr}`. Only contrast-enhanced scans
  (aorta >= 120 HU) are kept.

The directories are read from `$VAR3D_DATA` (default `./data`). Packed volumes are written to `$VAR3D_CACHE` (default
`./cache`). Pack each source once:

```
python -m var3d.ct3d build tcia msd msdts amos
```

### Train and sample

```
# stage 1: tokeniser (40k steps; --compile / --no-checkpoint only make it faster)
python scripts/train_tokenizer.py --out runs/tokenizer --compile --no-checkpoint

# encode a pool of 16k augmented volumes (+ the 16 TCIA validation volumes)
python scripts/encode_tokens.py --tok runs/tokenizer/best.pt --n 16000 --out runs/tokenizer/pool.pt

# stage 2: VAR3D (20k steps, batch 4; snapshots every 2.5k steps)
python scripts/train_var3d.py --tokens runs/tokenizer/pool.pt --out runs/var3d

# sample 8 volumes with autoguidance (10k-step snapshot, w = 2) -> NIfTI in HU
python scripts/sample.py --ckpt runs/var3d/model_020000.pt --guide runs/var3d/model_010000.pt --w 2 \
    --n 8 --out runs/var3d/samples
```

Other useful flags:

* `scripts/train_var3d.py --global-max 32` trains the global-attention ablation.
* `scripts/sample.py --tok2 <widened tokeniser> --out2 <dir>` decodes the same tokens with the widened decoder.
* `scripts/sample.py --cond dom_msd=1` samples another domain or pose.

See [`CONFIG.md`](CONFIG.md) for all hyper-parameters.

### Smoke test (CPU, a few seconds)

```
CUDA_VISIBLE_DEVICES="" python tests/smoke_test.py
```

The test builds the paper-size models to check their parameter and token counts. It then runs a tiny tokeniser and a
tiny VAR3D through tokenisation, one teacher-forced training step and KV-cached generation with autoguidance. It also
checks that the attention mask is block-causal and tile-sparse, and that the cached generation reproduces the
teacher-forced logits. If FlexAttention cannot be compiled on the CPU, the test uses eager FlexAttention, plus a dense
mask for the backward pass.

## Weights

Pretrained tokeniser and VAR3D weights are not included yet; they will be released.

## Licence

VAR3D is dual-licensed:

* **Open source:** GNU Affero General Public License v3.0 (AGPL-3.0-only), see [`LICENSE`](LICENSE). If you
  distribute a modified version or offer it as a network service, you must release its source code under the AGPL.
* **Commercial:** for use in proprietary products or services without the AGPL obligations, a commercial licence
  is available from the copyright holder, Mattias Heinrich (University of Luebeck, mattias.heinrich@uni-luebeck.de);
  see [`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md).

Every source file carries the SPDX identifier `AGPL-3.0-only OR LicenseRef-VAR3D-Commercial`.
