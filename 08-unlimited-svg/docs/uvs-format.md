# UVS1 weights container

Single-file, little-endian, mmap-friendly. Written by `tools/uvs.py`, loaded by the engine
and the numpy reference. A companion `<file>.uvs.json` manifest (human readable) and
`<file>.uvs.cfg` (key=value model constants read by the C harness) are always written next
to it.

## File header — 64 bytes

| off | type | field |
|----:|------|-------|
| 0 | char[4] | magic `UVS1` |
| 4 | u32 | version = 1 |
| 8 | u32 | n_tensors |
| 12 | u32 | table_off (= 64) |
| 16 | u64 | data_off (unused, 0) |
| 24 | u64 | flags (bit0: file contains quantized tensors) |
| 32 | u64 | file_size |
| 40 | u8[24] | reserved |

(`HDR = struct.Struct("<4sIIIQQQ24s")`, 64 bytes; C mirror in `src/run_decoder.c`.)

## Tensor table — `n_tensors` × 128 bytes

| off | type | field |
|----:|------|-------|
| 0 | char[72] | name, NUL padded |
| 72 | u32 | dtype: 0=F32 1=F16 2=BF16 3=Q8_0 4=Q4_0 5=Q4_0X |
| 76 | u32 | ndim (≤4) |
| 80 | u32[4] | dims (row-major) |
| 96 | u64 | offset (absolute file offset) |
| 104 | u64 | nbytes |
| 112 | u64[2] | reserved |

## Data section

Each tensor starts at a 64-byte-aligned offset. 2-D weights are row-major
`[out_dim, in_dim]`; block quantisation runs along the **last** (in_dim) dimension, and the
engine requires `in_dim % 32 == 0` for quantized matvecs (holds for 1280, 896, 1792, 6848).
1-D tensors (norms, aux vectors) are stored F32 in the default converter mode.

## Block formats

**Q8_0** — 34 bytes per block of 32 weights:
`fp16 d` (little-endian IEEE half), then 32 × `int8 q`. Dequant: `w = d * q`.
Quantise: `d = fp16(amax / 127)`, `q = rint(w / d)` clipped to [-127, 127].

**Q4_0** — 18 bytes per block of 32 weights:
`fp16 d`, then 16 packed bytes; low nibble = even index `q0`, high nibble = odd index `q1`.
Dequant: `w_i = d * (nibble_i - 8)`. Quantise: `d = fp16(amax / 7)`,
`q = rint(w / d)` clipped to [-8, 7], stored as `q + 8`.

**Q4_0X** — fast 4-bit format (dtype 5), block-128 with an optional 64-weight tail.
Layout per tensor is SoA: all packed nibble rows first, then all scale rows. Each row of
K weights (`K % 64 == 0`) has `U = K // 128` full 128-weight units
(64 packed nibble bytes + one little-endian `fp16` scale per unit), plus an optional
64-weight tail (32 packed nibble bytes + one `fp16` scale). Nibbles are four 32-weight
subblocks of 16 bytes (low nibble = even index). Quantise:
`d = fp16(0.88 * amax / 7.5)`, `n = rint(w / d + 7.5)` clipped to 0..15,
dequant `w = d * (n - 7.5)`. Size is 66 bytes per 128 weights (0.515625 B/weight).
The kernel quantises activations to int8 per 128/64 weights (`amax / 127`, no clipping)
and computes `2*sum(n*q) - 15*sum(q)` directly. Requires `in_dim % 64 == 0`; the
converter falls back to Q8_0 for other matmul shapes.

Notes:
- These are the simple symmetric formats; they are **not** llama.cpp's Q4_0/Q4_K/Q6_K
  layouts. Q8_0/Q4_0/Q4_0X here are self-contained (34 / 18 / 66 bytes per 32/32/128
  weights).
- `model.embed_tokens.weight` is stored F32 or Q8_0 (the row-lookup kernel dequantises Q8_0
  rows straight into f32 activations; Q4_0 would only save 0.7 GB but is not needed).
- BF16/F16 tensor payloads are passed through untouched; the engine does not read them yet.

## Converter

```
python3 tools/convert_uvs.py --in /path/to/Unlimited-SVG --out uvs/decoder-q8.uvs \
        --part decoder --dtype q8_0
```

`--part` selects which checkpoint tensors are packed (`decoder`, `vision`, `all`).
Decoder selection = `model.embed_tokens.*`, `model.norm.*`, `lm_head.*`, `model.layers.*`,
`model.image_newline`, `model.view_seperator`. It reads BF16/F32/F16 safetensors directly,
never needs torch, and streams one tensor at a time (peak RAM ~1 GB for the largest 165M
tensor in f32).

Sizes for the decoder part: F32 10.93 GiB, Q8_0 2.90 GiB, Q4_0 1.54 GiB, Q4_0X ~1.49 GiB
(1.604 GB; 2236 tensors when embeddings stay Q8_0).

`tools/convert_uvs.py --synth tiny.uvs --dtype q8_0` (or `tools/make_synth.py tiny.uvs q8_0`)
builds the 48-tensor synthetic model (hidden 64, 2 layers, 256 vocab) in the same naming
scheme, which is what `make test` uses to verify kernels and the whole decoder without the
6.7 GB download. Conv tensors whose last dim is not a multiple of 32 (e.g. the SAM patch
embed `[768,3,16,16]`) are automatically stored F32, so `--part vision` never fails on them.

## Synthetic model (`tools/make_synth.py`)

`hidden=64, n_layers=2, n_heads=4 (head_dim 16), vocab=256, dense_inter=96, moe_inter=32,
n_experts=8, top_k=2, n_shared=1, eps=1e-6, rope_theta=10000`.

## Host harness `.prompt` format

```
u32 n_pos
repeat n_pos:
  u32 kind       0 = token id, 1 = raw embedding vector
  kind 0: u32 token_id
  kind 1: f32[hidden]
```
Output (2 args after prompt): last-position logits, `f32[vocab]`.
Output (3 args + optional 4th `MAX_NEW`): if `MAX_NEW > 0`, `bin/decoder` runs greedy
generation after prefill and writes a stream of little-endian `u32` token ids (including
the final EOS id 1) to the output path; generation stops on EOS or after `MAX_NEW` tokens.
`MAX_NEW` is read before KV-cache allocation, so the cache is sized `prompt_len + MAX_NEW`.

## Config file (`<uvs>.cfg`)

`key=value` lines: `hidden, n_layers, n_heads, vocab, dense_inter, moe_inter, n_experts,
top_k, n_shared, eps, rope_theta, norm_topk_prob, routed_scaling, hidden_act`.
The real-model values written by the converter are the verified defaults of
`DeepseekV2Config`; for a retied model you would edit `norm_topk_prob=1`.
