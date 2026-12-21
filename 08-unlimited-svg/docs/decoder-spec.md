# Unlimited-SVG decoder spec (Part 2) — verified against the HF code

Source of truth: `baidu/Unlimited-SVG` → `config.json`, `configuration_deepseek_v2.py`,
`modeling_deepseekv2.py`, `modeling_unlimitedsvg.py`, `model.safetensors.index.json`
(2710 tensors, 6,672,212,480 bytes, all BF16).

`config.json` has `use_mla: false`, so `DeepseekV2DecoderLayer` picks
`ATTENTION_CLASSES["mha_eager"] = LlamaAttention`. **The "DeepSeek-V2" part is only the MoE
FFN; attention is a plain Llama-style full MHA with RoPE.** `qk_nope/rope/v_head_dims` and
`kv_lora_rank` are ignored in this mode.

## 1. Hyper-parameters (all defaults come from `DeepseekV2Config`; config.json omits them)

| | value | note |
|---|---|---|
| hidden_size | 1280 | |
| num_layers | 12 | |
| num_attention_heads / kv_heads | 10 / 10 | full MHA, head_dim = 128 |
| mlp (layer 0, dense) | intermediate 6848 | `silu(gate_proj(x)) * up_proj(x)` → `down_proj` |
| MoE (layers 1..11) | 64 routed experts, top-6, `moe_intermediate_size=896`, **2 shared experts** (one MLP of width 1792) | `first_k_dense_replace=1`, `moe_layer_freq=1` |
| router | `mlp.gate.weight` [64, 1280], `scoring_func=softmax`, `topk_method=greedy` | |
| `norm_topk_prob` | **false** → top-k weights are the raw softmax probs (sum < 1), `routed_scaling_factor=1.0` | do **not** renormalise |
| vocab_size | 129,280 | `<image>` token id = 128815, bos = 0, eos = 1 |
| rms_norm_eps | 1e-6 | RMSNorm: `w * x / sqrt(mean(x²)+eps)` |
| rope_theta | 10000.0 | `LlamaAttention`, full head_dim=128, rotate-half pairs `(i, i+64)`, inv_freq = theta^(-2i/128) |
| attention scale | 1/sqrt(128) | `attention_bias = false` everywhere |
| max_position_embeddings | 32768 | |
| hidden_act | silu | |
| tie_word_embeddings | **false** → `lm_head.weight` is separate from `embed_tokens.weight` | |

Decoder tensor count: **2234** (embed 1, lm_head 1, norm 1, + 12 layers × 6 (4 attn + 2 norms)
= 72, + layer-0 dense MLP 3, + 11 MoE layers × (1 router + 3 shared + 64×3 experts = 196) = 2156).
Plus 2 aux vectors (`image_newline`, `view_seperator`) → 2236 tensors in the `.uvs` file.

## 2. Tensor names and shapes (from the safetensors header)

```
model.embed_tokens.weight                 [129280, 1280]
lm_head.weight                            [129280, 1280]
model.norm.weight                         [1280]
model.image_newline                       [1280]      (part of the vector contract, not a weight)
model.view_seperator                      [1280]      (idem)

per layer l = 0..11:
  model.layers.{l}.input_layernorm.weight          [1280]
  model.layers.{l}.post_attention_layernorm.weight [1280]
  model.layers.{l}.self_attn.q_proj.weight         [1280, 1280]
  model.layers.{l}.self_attn.k_proj.weight         [1280, 1280]
  model.layers.{l}.self_attn.v_proj.weight         [1280, 1280]
  model.layers.{l}.self_attn.o_proj.weight         [1280, 1280]
  l = 0:   mlp.gate_proj.weight  [6848, 1280]
           mlp.up_proj.weight    [6848, 1280]
           mlp.down_proj.weight  [1280, 6848]
  l = 1..11:
           mlp.gate.weight                       [64, 1280]
           mlp.experts.{e}.gate_proj.weight      [896, 1280]   e = 0..63
           mlp.experts.{e}.up_proj.weight        [896, 1280]
           mlp.experts.{e}.down_proj.weight      [1280, 896]
           mlp.shared_experts.gate_proj.weight   [1792, 1280]
           mlp.shared_experts.up_proj.weight     [1792, 1280]
           mlp.shared_experts.down_proj.weight   [1280, 1792]
```
Vision tensors live under `model.sam_model.*` (SAM-ViT-B, 12 blocks), `model.vision_model.*`
(CLIP-L/14, 24 layers) and `model.projector.layers.{weight [1280,2048], bias [1280]}` — Part 1.

## 3. Forward pass (one position, Pre-RMSNorm, no biases anywhere)

For token / vector `x` at position `p`:

```
for l in 0..11:
  h  = rmsnorm(x, input_layernorm)
  q  = Wq h ; k = Wk h ; v = Wv h            # each [1280]
  q  = rope(q, p) ; k = rope(k, p)           # 10 heads x 128
  K[l][p] = k ; V[l][p] = v                  # KV cache, fp16 or f32
  attn = softmax_h( q_h · K[l][0..p]^T / sqrt(128) ) · V[l][0..p]   # per head
  x += Wo attn
  h  = rmsnorm(x, post_attention_layernorm)
  if l == 0:
      y = Wdown( silu(Wgate h) * Wup h )
  else:
      r   = softmax(Wrouter h)               # 64
      top = 6 largest entries of r          # stable descending
      y   = sum_{e in top} r[e] * Wdown_e( silu(Wgate_e h) * Wup_e h )
      y  += Wdown_sh( silu(Wgate_sh h) * Wup_sh h )      # shared expert, input is h (not residual)
  x += y
logits = lm_head( rmsnorm(x, model.norm) )   # [129280]
```

Sampling in the reference: greedy (`do_sample=False`), `repetition_penalty=1`,
`no_repeat_ngram_size=0`, `max_new_tokens=30000`, stop at eos. Our M5 sampler supports
the greedy default plus optional temperature/top-p and HF-style no-repeat-ngram masking;
generation always stops at EOS and is capped at 30000 new tokens (including EOS).

## 4. Vector contract (handoff from Part 1)

There is no embedding lookup for image positions: the vision side produces the
replacement embeddings directly. With `crop_mode=False`, `base_size = image_size = 2048`:

1. `image_newline` is appended to every row of the 32×32 global feature grid →
   `32 × 33 = 1056` vectors; then `view_seperator` → **1057 vectors of 1280** (f32/bf16).
2. Token ids for the prompt `"<image> SVG:"`:
   `[0 (bos)] + [128815] * (33*32 + 1 = 1057) + tokens(" SVG:")`.
3. The 1057 vectors replace the embeddings of the 1057 `<image>` positions
   (`masked_scatter_` in `modeling_unlimitedsvg.py`). All other positions come from
   `embed_tokens` (or a prompt token id in this repo's `.prompt` format).
4. Position ids are the plain sequence indices `0..n-1` (the image block occupies 1057 positions).

Both `bin/decoder` (M3/M5 pure-NASM, static ELF) and `bin/run_decoder` (M2 C harness)
read exactly that: `<out>.prompt` = `u32 n_pos`, then per position `u32 kind` + (`u32
token_id` if kind=0, or `f32[1280]` if kind=1), and write `f32[vocab]` logits for the last
position (the next token is `argmax`). `bin/decoder` additionally accepts an optional 4th
positional argument `MAX_NEW` (or `--max-new N`): with `MAX_NEW > 0` it generates
in-process (KV cache sized `prompt_len + MAX_NEW`, stopped by EOS id 1 or after `MAX_NEW`
tokens, with `MAX_NEW` clamped to the hard cap **30000**) and writes the generated token
ids as little-endian `u32` values to the output path. The output stream includes the final
EOS id when one is generated. All options can be mixed with the positional arguments:

```
decoder model.uvs prompt.bin out [MAX_NEW]
        [--max-new N] [--temperature T | --temp T] [--top-p P]
        [--no-repeat-ngram N | --no-repeat-ngram-size N]
        [--seed S] [--greedy]
        [--tok tokenizer.uvt --text out.txt] [--svg out.svg] [--skip-special]
```

**Sampling contract (M5).** Greedy is the default (`--temperature 0`, `--greedy`).
With `T > 0`, logits are divided by `T` and softmaxed; `--top-p P < 1` keeps the
smallest set of highest-probability tokens whose cumulative mass reaches `P`, then samples
from that nucleus (`P >= 1` samples the full distribution). Providing `--top-p` without
`--temperature` implies `T = 1`. `--no-repeat-ngram N` (N >= 1; N=1 forbids reusing any
history token) masks tokens that would continue an already-seen N-gram anywhere in the
history; prompt positions are included and vector slots count as `<image>` id 128815.
If every token would be banned the mask is skipped. Random draws use xorshift64* seeded
by `--seed S` (S=0 is a valid deterministic seed); without `--seed` the seed comes from
`getrandom` (syscall 318) with a fixed fallback.

**Streaming / SVG contract.** `--text` requires `--tok UVT1` and generation mode and
streams each emitted token's raw bytes through a streaming UTF-8 lossy transcoder
(U+FFFD replacement, incomplete sequences buffered across token boundaries, exactly
matching `bin/tokenizer decode` / Python `decode("utf-8", "replace")`). `--svg` likewise
requires `--tok` and writes only the first complete `<svg` ... `</svg>` byte span (prefix
text before `<svg` and suffix after `</svg>` are omitted), closing the file as soon as
`</svg>` is seen. `--skip-special` drops tokens whose UVT1 flag bit 0 is set. `--text` and
`--svg` may be used independently or together. All paths above use raw Linux syscalls only
(`open/read/fstat/write/close/brk/getrandom/exit`); the binary remains static ELF with no
libc or dynamic linker.

## 5. Storage / compute budget (decoder only)

| dtype | decoder size | fits RTX 3090 24 GB |
|---|---|---|
| f32 / bf16 | 10.9 GiB / 6.2 GiB | yes (with vision tower) |
| q8_0 (34 B / 32) | 2.90 GiB | yes |
| q4_0 (18 B / 32) | 1.54 GiB | yes |

Active params per generated token: **~0.574 B** (lm_head 165.5 M + 12× attn 78.6 M +
layer-0 dense 26.3 M + 11×(6×3·896·1280 + 3·1792·1280 + 64·1280) ≈ 304 M). At q4_0 that is
≈ 320 MB of weight reads per token → on a 3090 (~0.9 TB/s peak, ~60–80 % achievable) this is
a few hundred tok/s ceiling, i.e. **a 30k-token SVG in the order of minutes**. The 3090 is
memory-bandwidth-bound, not FLOP-bound, for batch-1 decode: the win is keeping all weights in
VRAM and touching each active expert exactly once.

KV cache at 32768 positions: 12 layers × 2 × 32768 × 1280 × 2 B = **2.0 GiB** (fp16).

Note the q4_0/q8_0 formats here are the simple blockwise symmetric ones defined in
`docs/uvs-format.md` (q4_0: 4-bit, d = amax/7; q8_0: 8-bit, d = amax/127). They are not
llama.cpp's Q4_K/Q4_0 layouts — a K-quant conversion is an optional later milestone.
`model.embed_tokens.weight` is always stored f32 or q8_0 (row lookup kernel).
