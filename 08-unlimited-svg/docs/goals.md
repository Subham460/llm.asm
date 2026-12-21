# Goals — unlimited-svg-asm

## Mission

Bring **`baidu/Unlimited-SVG`** (DeepEncoder + 0.5B-active MoE decoder, 3.34B total
parameters, image → SVG) to **pure x86-64 NASM / bare metal**, in the zero-bloat,
libc-free spirit of `alesha-pro/llm.asm`.

The target is a small, auditable, statically linked engine that can turn an image into
SVG on a Linux machine with no Python, no PyTorch, no C runtime helpers in the hot path,
and eventually on a bare-metal loader/OS of our own.

## Architecture split

The port is cut at the model's **vector contract**:

```
image ──Part A (DeepEncoder)──> 1057 × 1280 vectors ──Part B (decoder)──> SVG text
       preprocess, SAM-ViT-B,        [bos] + vectors +           12-layer Llama-MHA +
       CLIP-L/14, neck,              tokenize(" SVG:")           DeepSeek MoE, lm_head,
       projector, newlines                                       greedy sampler
```

Part A and Part B can be developed and verified independently as long as they agree on
the vector contract (`docs/decoder-spec.md`).

## Design principles

1. **No assumptions about the model.** Every shape, tensor name, norm, activation,
   attention variant, router rule and prompt detail is checked against the real Hugging
   Face config / source / checkpoint header and recorded in `docs/`.
2. **Production engine has no libc.** `bin/decoder` is a freestanding ELF with its own
   `_start`, raw Linux syscalls (`open`, `read`, `fstat`, `write`, `close`, `brk`, `exit`),
   no dynamic linker and no `mmap`. Math that would normally need libm (RoPE sin/cos/log,
   `expf`) is implemented in x87/SSE/AVX2.
3. **Parity at every milestone.** Each kernel and the full decoder are checked against a
   numpy reference. Synthetic models use the exact checkpoint naming scheme so the whole
   test suite runs in milliseconds without the 6.7 GB checkpoint.
4. **Self-contained weights.** A simple documented `UVS1` container (`docs/uvs-format.md`)
   stores F32/F16/BF16/Q8_0/Q4_0 tensors, a manifest and a key=value config. The converter
   streams safetensors one tensor at a time, so no PyTorch is needed to convert weights.
5. **Small, reproducible, honest.** Keep host-side helpers clearly marked as temporary
   host tools, and list what is verified vs. what is still missing in
   `docs/milestones.md`.
6. **Own the whole stack.** The long-term goal is own tokenizer, own sampler, own
   DeepEncoder kernels, own CPU/GPU compute and, eventually, a bare-metal target — while
   keeping every step testable on ordinary Linux.

## Roadmap and goals

### Part B — decoder (working end-to-end on real weights)

- **M0–M3 — done:** architecture spec, UVS1 converter, synthetic model, NASM kernels,
  full decoder forward parity, freestanding pure-NASM engine `asm/decoder.asm`.
- **M4 — done:** offline tokenizer/detokenizer. `tools/make_tok.py` packs the
  128,827-token byte-level BPE vocab, merges and added specials (`bos=0`, `eos=1`,
  `pad=2`, `<image>=128815`) into a documented `UVT1` binary; freestanding NASM
  `bin/tokenizer` encodes/decodes with raw syscalls; `make_prompt.py`, `detok.py` and
  `svg_extract.py` no longer depend on host Python `tokenizers`; 13/13 golden/fuzz/
  corpus/decode/prompt/hygiene tests pass (`tests/toktest.py`).
- **M5 — done:** the in-process generation loop in `asm/decoder.asm` keeps the KV cache
  resident and supports greedy default, temperature, nucleus top-p, no-repeat-ngram,
  deterministic `--seed`, EOS stop and a hard 30k-token cap. With `--tok UVT1 --text out
  --svg out.svg` it streams lossy UTF-8 text across token boundaries and writes the first
  `<svg>...</svg>` span directly, all in the freestanding binary (11/11 M5 tests).
- **M6 — next verification:** golden-logit comparison against HF Transformers (eager
  attention, BF16) on the same prompts/vectors; target top-1 agreement, top-5 overlap
  > 0.999 and logit cosine > 0.999 for q8_0/q4_0. End-to-end real-weight generation
  already works (see below), but has not yet been numerically compared to HF logits.
- **M7 — performance and GPU:** multi-thread AVX2/AVX-512 CPU decode, fp16 KV cache,
  grouped-expert GEMV, then SM86/GPU kernels following the `llm.asm` approach
  (HMMA/quantized GEMV, split-K attention, weights resident in VRAM, GPU prefill).
- **Memory / streaming:** incremental weight loading and a process-resident generate
  loop; reduce the current RAM footprint (weights read sequentially into a `brk` arena).

### Part A — DeepEncoder (CPU reference done, pure-asm/GPU pending)

- **A0–A3 — reference done in `tools/partA_torch.py`:** image flatten/pad/preprocess,
  SAM-ViT-B (window 14, global layers 2/5/8/11, decomposed relative position bias,
  neck + stride-2 convs), CLIP-L/14 transformer, concat + projector, `image_newline` and
  `view_seperator` → 1057×1280 contract. Verified against the official DeepEncoder code
  at f32/1024 (max diff 1.94e-5, min row cosine 0.9999998) and used end-to-end at 2048.
- **A4 — next:** port the vision pipeline to pure NASM/GPU. Add isolated tests for
  conv2d, LayerNorm/LayerNorm2d, window partition/unpartition, relative-position bias,
  bicubic position interpolation, GELU/quick-GELU, CLIP softmax attention and projector.
- **Already-established facts:** vision weights are ~0.4B parameters (BF16 ≈ 0.8 GB);
  SAM at 2048² has 16384 tokens and four global-attention layers, so memory-efficient
  chunking (query-chunked attention / flash-style kernels) is mandatory; CLIP
  consumes SAM's 1024-dim token grid and does not use its own patch conv.
- **Image ingestion:** long-term native PNG/JPEG decode + resize; initially use a host
  preprocess step or raw RGB/PPM input.

### Cross-cutting goals

- **Bare-metal OS path:** keep the engine syscall-only and portable into a minimal
  kernel/userspace; add a bare-metal loader/boot target when CPU/GPU paths mature.
- **Quantization:** Q8_0/Q4_0 already implemented; evaluate quality/size trade-offs on
  the real checkpoint and optional faster block formats while keeping the format
  documented and self-contained.
- **Documentation as a first-class artifact:** architecture facts, tensor maps, file
  formats, milestone status, known limits and reproducible commands live in `docs/` and
  evolve with the code.
- **Reproducibility:** `make test` runs kernels + synthetic decoder parity for f32/q8_0/
  q4_0 with both the C reference harness and the pure-NASM engine; `tools/e2e.py` drives
  image → SVG with the real checkpoint and Part A reference.

## Current verified state (2026-12-21)

- `make test`: **53 PASS** — 11/11 kernel parity, 9/9 M2 C-harness decoder parity,
  9/9 M3 pure-NASM engine parity (f32/q8_0/q4_0, max diff ~4–7e-7, argmax identical),
  11/11 M5 sampler/streaming tests (greedy/EOS/cap, temperature seeds, top-p nucleus,
  no-repeat-ngram incl. vector slots/all-banned, lossy UTF-8, direct SVG, static ELF),
  13/13 M4 tokenizer parity vs HF oracle (packer, fixed+fuzz encode, SVG corpus,
  decode/lossy UTF-8, prompt contracts, static ELF hygiene).
- **Real checkpoint converted:** `baidu/Unlimited-SVG` safetensors → `uvs/decoder-q8.uvs`
  (2236 tensors, 3.12 GB, Q8_0).
- **Real end-to-end result:** `assets/circles.png` (three overlapping coloured circles)
  → Part A at 2048² → 1057×1280 vectors → pure-NASM `bin/decoder` greedy generation →
  **218 tokens, EOS, valid SVG** containing the white background and the three circles
  with expected colours and centres (~(513,361), (365,619), (659,621), r≈249).
  Artifacts: `output/e2e-circles/`.
- `bin/decoder` is a static, libc-free ELF with raw syscalls and an in-process greedy
  decode loop.

## Explicit non-claims / known gaps

- Part A is currently a PyTorch CPU reference, **not yet pure NASM/GPU**.
- The own tokenizer (M4) is complete for UTF-8 text input; invalid raw UTF-8 bytes
  in the encoder are treated per-byte rather than rejected.
- HF golden-logit parity on real weights has not been run (the real circle test is an
  end-to-end semantic check; synthetic tests verify the math).
- CPU decoder is single-threaded and scalar/AVX2; ~100 ms per token on the q8_0 model on
  2 slow vCPUs, so GPU/multi-thread work is required for practical large-scale use.
- The 3.1 GB Q8_0 weights are generated locally by `tools/convert_uvs.py` and are not
  committed to Git; source, docs, tools, tests, synthetic fixtures and the small circle
  example artifacts are committed.

## Definition of done (long-term)

A single standalone binary (or bare-metal image) that ingests an image and emits a valid
SVG using only our own code and weights converted from the official checkpoint, with:
no Python/libc runtime dependency, documented formats, passing CPU parity tests, real
HF-logit validation, and a GPU path fast enough for interactive generation.
