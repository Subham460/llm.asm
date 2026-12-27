# unlimited-svg-asm

Zero-bloat, libc-free-friendly port of **`baidu/Unlimited-SVG`** (DeepEncoder + 0.5B-active
MoE decoder, 3.34B params, redraws any image as SVG) toward pure x86-64 NASM / bare metal,
in the spirit of `alesha-pro/llm.asm`.

The work is split at the **vector contract** of the model:

| Part | Scope | Status |
|---|---|---|
| **A — image → vectors** | image preprocess → SAM-ViT-B → CLIP-L/14 → neck → projector → 1057×1280 embeddings | CPU/PyTorch reference implemented (`tools/partA_torch.py`), verified against the official DeepEncoder (see `build/e2e` notes); pure-NASM/GPU kernels still todo |
| **B — vectors → SVG** | 12-layer decoder (Llama-MHA + DeepSeek MoE), tokenizer, sampler (greedy/temperature/top-p/no-repeat-ngram), streaming text + direct SVG | **this repo**: NASM kernels, synthetic parity, freestanding pure-NASM decoder/tokenizer, M5 sampler/streaming, real q8_0 weights converted and end-to-end SVG generated. HF logit parity / GPU next |

Everything in `docs/` is derived from the actual HF checkpoint/config/code, not from
memory: `docs/decoder-spec.md`, `docs/uvs-format.md`, `docs/partA-vision.md`,
`docs/milestones.md`, and the mission/roadmap in `docs/goals.md`.

## What is verified right now

```
$ make test                              # 53 PASS overall
PASS gemv_f32  ... PASS argmax            (11/11 kernels, max diff <= 2.4e-7 vs numpy)
[PASS] ...                                (11/11 M5 sampler/streaming tests)
[PASS] tokens-L4      max|diff|=5.96e-07  argmax got=82 exp=82      (f32 model)
[PASS] tokens-L6      max|diff|=4.77e-07  argmax got=110 exp=110
[PASS] mixed-vec+tok  max|diff|=5.96e-07  argmax got=141 exp=141
... same for q8_0 and q4_0 quantised weights (9/9 decoder cases, diff <= 7.2e-7)
$ file bin/decoder
bin/decoder: ELF 64-bit LSB executable, x86-64, statically linked   (no libc, no ld.so)
$ python3 tests/parity.py build/tiny-q8.uvs --bin bin/decoder    # M3 pure-NASM engine
[PASS] ... max|diff|<=1.4e-07  (9/9 across f32/q8_0/q4_0)
```

The synthetic model (`tools/make_synth.py`) uses the **exact checkpoint tensor names,
layer roles and math** with tiny dims (hidden 64, 2 layers: dense + MoE 8 experts top-2 +
shared, vocab 256), so parity is meaningful without the 6.7 GB download. Prompts can be
token ids, raw f32 vectors, or a mix — the same contract Part A hands to Part B (1057
image vectors + `" SVG:"` tokens).

### Real-checkpoint end-to-end run (done)

With the real `baidu/Unlimited-SVG` safetensors converted to `uvs/decoder-q8.uvs`
(2236 tensors, 3.12 GB) and `assets/circles.png` (three overlapping coloured circles):

```
image (2048x2048) -> tools/partA_torch.py -> 1057 x 1280 vectors
  -> tools/make_prompt.py -> [bos] + 1057 vectors + toks(" SVG:")
  -> ./bin/decoder uvs/decoder-q8.uvs prompt.bin tokens.bin 12000   (pure NASM, greedy)
  -> tools/detok.py -> output/e2e-circles/output.svg
```

The greedy engine stopped on EOS after **218 tokens** and produced a well-formed SVG containing
the white background and three paths with the expected colours/centres
(`#ed6b6c`, `#6bcd80`, `#708bf2`; centres ~(513,361), (365,619), (659,621), r≈249).
Artifacts: `output/e2e-circles/{input.png,output.svg,output.txt,tokens.bin}`.
Part A reference parity check (PyTorch vs the official `deepencoder.py` model, f32, 1024
input): max|diff| 1.94e-5, mean 2.2e-7, min row cosine 0.9999998.

## Layout

```
asm/kernels.asm        AVX2+FMA+F16C NASM kernels: gemv f32/q8_0/q4_0/q4_0x, rmsnorm, silu_mul,
                       add, embed_row, softmax, topk, argmax, internal expf (no libc)
asm/decoder.asm        M3+M5 freestanding engine: _start, raw syscalls, sequential UVS1
                       loader, cfg parser, RoPE, causal attention + KV cache, layer/MoE
                       orchestration, lm_head, sampler, streaming lossy UTF-8/SVG ->
                       bin/decoder (static, no libc)
asm/tokenizer.asm      M4 freestanding tokenizer/detokenizer over UVT1 -> bin/tokenizer
src/run_decoder.c      M2 host harness (libc + mmap C orchestration), kept as reference
tools/uvs.py           UVS1 container read/write, Q8_0 / Q4_0 / Q4_0X quant, numpy dequant
tools/convert_uvs.py   safetensors -> UVS1 converter (decoder / vision / all parts)
tools/make_synth.py    synthetic model in checkpoint naming scheme
tools/make_tok.py      tokenizer.json -> UVT1 binary packer (stdlib only)
tools/partA_torch.py   Part A DeepEncoder reference (PyTorch CPU): image -> vectors.npy
tools/make_prompt.py   vectors.npy + UVT1 tokenizer suffix -> decoder .prompt binary
tools/detok.py         generated u32 token ids -> text via bin/tokenizer
tools/svg_extract.py   extract first complete <svg>...</svg> + XML well-formedness check
tools/e2e.py           end-to-end driver (image -> SVG)
tests/ktest.py|.c     per-kernel parity vs numpy
tests/parity.py        end-to-end decoder parity vs numpy reference
tests/toktest.py       tokenizer parity vs HF tokenizers (oracle only)
tests/m5test.py        sampler/greedy/EOS/cap/ngram/streaming/direct-SVG tests
docs/                  verified architecture, container/tokenizer formats, Part A notes, milestones
```

## Quick start

```sh
make test                              # build all + kernels/parity/M5 sampler/tokenizer tests

# own tokenizer (needs tokenizer.json; tests use HF only as an oracle)
python3 tools/make_tok.py --json /content/weights/tokenizer.json --out build/tokenizer.uvt
./bin/tokenizer build/tokenizer.uvt encode in.txt ids.bin
./bin/tokenizer build/tokenizer.uvt decode ids.bin out.txt --skip-special

# real weights (needs the 6.7 GB checkpoint; ~2.90 GiB at q8_0, ~1.49 GiB at q4_0x)
python3 tools/convert_uvs.py --in /path/to/Unlimited-SVG --out uvs/decoder-q4x.uvs \
        --part decoder --dtype q4_0x
./bin/decoder uvs/decoder-q8.uvs prompt.bin logits.bin     # one-shot last-position logits
./bin/decoder uvs/decoder-q8.uvs prompt.bin tokens.bin 30000   # greedy decode -> u32 ids
# M5 sampling + direct streaming text / SVG (tokenizer required for --text/--svg):
./bin/decoder uvs/decoder-q8.uvs prompt.bin tokens.bin 30000 \
        --temperature 0.8 --top-p 0.9 --no-repeat-ngram 5 --seed 42 \
        --tok build/tokenizer.uvt --text output.txt --svg output.svg --skip-special
# greedy default: --temperature 0 / --greedy; cap is always <= 30000 tokens
# or ./bin/run_decoder for the M2 C/libc harness

# full pipeline with the CPU Part A reference (requires /content/weights/tokenizer.json)
python3 tools/e2e.py --image assets/circles.png \
        --safetensors /content/weights/model.safetensors \
        --uvs uvs/decoder-q8.uvs --size 2048 --max-new 12000 \
        --out-dir output/e2e-circles
```

`prompt.bin`: `u32 n_pos`, then per position `u32 kind` + (`u32 token_id` for kind 0, or
`f32[1280]` for kind 1). See `docs/uvs-format.md`. In generation mode `MAX_NEW > 0` the
engine writes a stream of little-endian `u32` token ids (including the final EOS) instead
of logits; EOS is token 1 and stops generation. `bin/decoder` remains fully static with
no libc.

## Verified model facts that shaped the port

* `use_mla: false` → attention is **plain Llama-style full MHA** (10 heads × 128), *not*
  MLA; DeepSeek-V2 shows up only in the MoE FFN (64 routed experts, **top-6**, **raw
  softmax weights — not renormalised** — plus 2 shared experts = one 1792-wide MLP).
* `lm_head` is **untied** (`tie_word_embeddings` default false) and the vocab is 129,280.
* Layer 0 is dense (intermediate 6848); layers 1–11 are MoE (intermediate 896).
* Decoder-only footprint: 10.93 GiB f32, **2.90 GiB q8_0**, **1.54 GiB q4_0**, **1.49 GiB q4_0x**.
* Active params per token ≈ 0.574 B → ~320 MB weight reads/token at q4_0, ~298 MB at q4_0x
  (block-128 SoA with Q8_0 embeddings).
* KV cache at 32768 positions: 2.0 GiB (fp16). `image_newline` and `view_seperator` are
  part of the Part A → Part B vector contract (1057 = 32×33+1 rows of 1280).

## Known gaps / honest caveats

* **Part A** is currently a PyTorch CPU reference (`tools/partA_torch.py`), not yet pure
  NASM/GPU; it implements preprocess + SAM-ViT-B + CLIP-L/14 + neck + projector + newline/
  separator and matched the official DeepEncoder f32 output (1024 input, max diff 1.94e-5).
  At 2048 the SAM global attention is chunked over queries so it fits CPU RAM (~6 min on
  2 cores).
* **Tokenizer (M4)** is **done**: `tools/make_tok.py` packs `UVT1`, the freestanding
  NASM `bin/tokenizer` encodes/decodes with lossy UTF-8 output, and
  `make_prompt.py` / `detok.py` / `svg_extract.py` no longer use HF `tokenizers`
  (13/13 `tests/toktest.py` PASS vs. the HF oracle).
* **Sampler (M5)** is **done** in the freestanding decoder: greedy default, optional
  temperature / top-p / no-repeat-ngram / seed, hard 30k-token cap, EOS stop, lossy UTF-8
  streaming `--text` and direct first-`<svg>...</svg>` extraction `--svg`. The pre-M5 real
  circle output was extracted with host helpers; the new in-decoder streaming path is
  verified by `tests/m5test.py` on the tiny model (including the real UVT1 tokenizer).
* **HF-logit parity (M6)** on real weights has not been run (this sandbox has no GPU and
  no spare RAM for both BF16 models); real-weight end-to-end output is semantically exact
  for the circle test, and synthetic parity covers the math. GPU kernels (M7) are todo.
* M3 engine is a single-threaded AVX2/FMA CPU path (attention dot/axpy and softmax
  vectorised, RoPE scalar). Measured on the 2.2 GHz Xeon sandbox with the real q4_0x
  checkpoint: steady short-prompt decode ~31 tok/s (median), and on the 276-position
  circles image prompt ~27–29 tok/s decode-only (~15 s wall for 495 prefill+decode
  positions). Real q8_0 decode is ~3× slower. The weights are read sequentially into a
  heap arena (RAM ≈ file size: 3.1 GB at q8_0, 1.5 GiB at q4_0x); persistent
  cross-process KV cache / GPU offload is future work.
* `uvs_topk` breaks ties by lowest index (matches the numpy reference; torch.topk order
  does not matter because expert outputs are summed).
* `llm.asm` upstream is MITNC-1.0; this is a standalone independent implementation of
  the model architecture (model weights/licence: MIT per the HF card).
