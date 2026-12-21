# Part A (DeepEncoder) working notes — image → 1057×1280 vectors

Extracted from `deepencoder.py` / `modeling_unlimitedsvg.py` + the real safetensors header.
CPU reference implementation: `tools/partA_torch.py` (PyTorch + safetensors). Verified
against the official DeepEncoder at f32/1024 (max diff 1.94e-5, min row cos 0.9999998) and
used end-to-end at 2048 on `assets/circles.png`. Pure-NASM/GPU kernels still todo; tensor
map below is also what `convert_uvs.py --part vision` packs.

## Pipeline (crop_mode=False, base_size = image_size = 2048)

```
image → flatten alpha on white, pad to 2048×2048 gray(127), bicubic
      → RGB, normalize mean=std=0.5 (x/127.5 - 1), NCHW f32/bf16
      → SAM:    patch_embed(16,16,s16) → +pos_embed(64×64, bicubic→128×128)
                → 12 blocks → neck(1×1 conv 768→256, LN2d, 3×3 conv 256→256, LN2d)
                → net_2(3×3 s2 256→512) → net_3(3×3 s2 512→1024)      [1024, 32, 32]
      → CLIP-L/14 transformer over the 1024 SAM tokens (concat cls + pos interp 16×16→32×32)
                → 24 layers, 1024w, 16 heads, MLP 4096, quick-GELU, LN eps 1e-5
      → drop cls; concat(CLIP[1024,1024], SAM_flat[1024,1024]) = [1024, 2048]
      → projector Linear(2048→1280)+bias                                 [1024, 1280]
      → reshape 32×32×1280; append image_newline to each row → 32×33×1280 = [1056,1280]
      → append view_seperator → [1057, 1280]        ← Part B input (decoder-spec §4)
```

## Tensor map (from the checkpoint header; `N` = layer/block index)

```
model.sam_model.patch_embed.proj.{weight[768,3,16,16], bias[768]}
model.sam_model.pos_embed                                [1, 64, 64, 768]
model.sam_model.blocks.N.{norm1,norm2}.{weight,bias}     [768]        N=0..11
model.sam_model.blocks.N.attn.qkv.{weight[2304,768], bias[2304]}
model.sam_model.blocks.N.attn.proj.{weight[768,768], bias[768]}
model.sam_model.blocks.N.attn.rel_pos_h, rel_pos_w       [27, 64]     (2*window-1, head_dim)
model.sam_model.blocks.N.mlp.lin1.{weight[3072,768], bias[3072]}
model.sam_model.blocks.N.mlp.lin2.{weight[768,3072], bias[768]}
model.sam_model.neck.0.{weight[256,768,1,1]}  neck.1 LN2d [256]
model.sam_model.neck.3.{weight[256,256,3,3]}  neck.4 LN2d [256]      (indices: see header)
model.sam_model.net_2.weight                             [512, 256, 3, 3]
model.sam_model.net_3.weight                             [1024, 512, 3, 3]

model.vision_model.embeddings.class_embedding            [1024]
model.vision_model.embeddings.position_embedding.weight  [257, 1024]  (16×16 + cls)
model.vision_model.embeddings.patch_embedding.weight     [1024,3,14,14]  (present, unused: SAM tokens are fed in)
model.vision_model.pre_layrnorm.{weight,bias}            [1024]
model.vision_model.transformer.layers.N.self_attn.qkv_proj.{weight[3072,1024], bias[3072]}
model.vision_model.transformer.layers.N.self_attn.out_proj.{weight[1024,1024], bias[1024]}
model.vision_model.transformer.layers.N.mlp.fc1.{weight[4096,1024], bias[4096]}
model.vision_model.transformer.layers.N.mlp.fc2.{weight[1024,4096], bias[1024]}
model.vision_model.transformer.layers.N.layer_norm1/2.{weight,bias}     [1024]   N=0..23
model.vision_model.transformer.layers.N.mlp... (24 layers total)
model.vision_model.transformer.layers.N...  plus final norm: see header (ln_post)

model.projector.layers.{weight[1280,2048], bias[1280]}
model.image_newline      [1280]     -> used by Part B contract
model.view_seperator     [1280]
```

## Ops Part A must implement (beyond Part B's kernel set)

* conv2d (patch embed 16×16 stride 16, 1×1, 3×3 same, 3×3 stride 2) — matmul with
  im2col / direct loops, bf16/f32 accumulation
* LayerNorm (eps 1e-6 SAM, 1e-5 CLIP) and LayerNorm2d (channels-first, eps 1e-6)
* GELU (quick_gelu for CLIP: `x * sigmoid(1.702 x)`) and GELU (SAM MLP uses `nn.GELU` ≈ erf/tanh)
* window partition/unpartition (14×14) + relative-position bias gather-add
  (`rel_h[qh, kh] + rel_w[qw, kw]`, tables `[27,64]` per head split `[12, 64?]` — verify split
  in `Attention.forward`: it splits rel_pos into per-head chunks of `head_dim`; shape [27, 64]
  per head? confirm against `deepencoder.Attention` when implementing)
* bicubic interpolation of pos embeds (SAM 64→128, CLIP 16→32) at load time
* attention (`softmax(qk^T * scale) v`) for 16384-token SAM global layers (4 of 12) and
  1024-token CLIP layers — the heavy memory/compute item
* image ingestion: PNG/JPEG decode + resize (host step first, asm decoder later)

## Sizing

Vision params ≈ 0.4 B (SAM 89 M + CLIP 303 M + neck/proj ~10 M) → BF16 ≈ 0.8 GB; total
checkpoint 6.67 GB of which decoder (BF16) is 6.15 GB. Quantising the vision towers is not
recommended (conv + LayerNorm + small matmuls), keep BF16/FP32; the 24 GB 3090 has room.

## First parity target for Part A

Given a 2048² RGB input, compare the 1057×1280 output against the HF `UnlimitedSVGModel`
(bf16 on GPU, eager) — cosine ≥ 0.9995 and, once plugged into Part B, identical first SVG
tokens.
