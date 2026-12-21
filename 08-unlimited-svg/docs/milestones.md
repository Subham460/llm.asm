# Milestone ladder — full bare-metal port

Two halves, developed independently and meeting at the **vector contract** in
`docs/decoder-spec.md` §4 (`1057 × 1280` embeddings + token ids):

* **Part A — image → vectors** (DeepEncoder: preprocess, SAM-ViT-B, CLIP-L/14, neck, projector, newline/separator)
* **Part B — vectors → SVG** (decoder: 12-layer MHA+MoE, tokenizer, sampler, SVG extraction)

Part B is in this repo now. Part A has a CPU/PyTorch reference (`tools/partA_torch.py`)
and its spec notes in `docs/partA-vision.md`; pure-NASM/GPU Part A kernels are still todo.

## Part B status (decoder)

| id | deliverable | acceptance | status |
|----|-------------|------------|--------|
| M0 | Verified architecture spec, `UVS1` container, converter (`tools/convert_uvs.py`), synthetic model in real naming scheme (`tools/make_synth.py`) | converter reproduces all 2234 decoder tensor names/shapes of the real checkpoint (checked against the HF safetensors header); synth model loads | **done** (real 6.7 GB file not downloaded here — converter tested on header + synthetic safetensors; see "open items") |
| M1 | NASM kernels: `gemv_f32`, `gemv_q8_0`, `gemv_q4_0`, `rmsnorm`, `silu_mul`, `add`, `embed_row` (f32/q8_0), `softmax`, `topk`, `argmax`, plus an accurate internal `expf` (no libc) | per-kernel parity vs numpy `tests/ktest.py` | **done**: 11/11 pass, max abs diff ≤ 2.4e-7 |
| M2 | Full decoder forward on the vector contract: pre-RMSNorm, RoPE, causal MHA with KV over the prompt, dense layer 0, MoE layers 1–11 (softmax router + top-6 raw weights + 2 shared experts), final norm + separate `lm_head`; prompts can mix token ids and raw f32 vectors | `tests/parity.py`: logits match numpy reference on f32, q8_0 and q4_0 models, tokens-only and vector prompts | **done**: max diff 5–7e-7, argmax identical in all 9 runs (C orchestration in `src/run_decoder.c`, kernels in NASM) |
| M3 | Production engine in pure NASM: `asm/decoder.asm` owns `_start`, layer loop, MoE routing, RoPE, causal attention, KV cache and scratch/arena management; raw Linux syscalls only (`open/read/fstat/write/close/brk/exit`), sequential load of UVS1 into a brk arena (no mmap), own key=value cfg parser, x87 `fsin/fcos/fyl2x` trig/log, internal `expf`, AVX2 attention dots/axpy | same parity numbers as M2, binary has no dynamic deps, runs from a bare Linux ELF | **done**: `bin/decoder` is a 25 KB statically linked ELF (`ld`, no libc), no mmap; 9/9 parity cases vs numpy max diff 4.2–6.6e-7 (plus L=48 stress vs C harness 4.8e-7). Positions are streamed one at a time through the prompt with the KV cache resident for the whole sequence; a persistent cross-process cache / in-process generate loop comes with the M5 sampler (the decode step is the same loop with one position) |
| M4 | Tokenizer/detokenizer: DeepSeek byte-level BPE, 129,280 tokens + added specials (bos 0, eos 1, pad 2, `<image>` 128815); offline `tools/make_tok.py` packs vocab+merges into a binary trie/rank table; detokenizer emits UTF-8; prompt assembly `[bos] + [<image>]*1057 + tok(" SVG:")`; SVG extraction `<svg …></svg>` + XML well-formedness check | token ids match `AutoTokenizer` on the prompt and on decoded SVG text; round-trip detokenize | **done**: `tools/make_tok.py` → `UVT1` (128,827 tokens / 4,279 added / 124,292 merges / 262,144 buckets), freestanding `bin/tokenizer` (`asm/tokenizer.asm`, raw syscalls, static ELF) encode/decode, lossy UTF-8 decode, `tools/make_prompt.py` + `tools/detok.py` rewired to `bin/tokenizer`, `tools/svg_extract.py`; `tests/toktest.py`: **13/13 PASS** (packer determinism, fixed+fuzz golden encode, real SVG corpus, decode parity, prompt contracts, static binary hygiene) |
| M5 | Sampler + generation loop: greedy default, optional temperature/top-p/no-repeat-ngram, seed, stop on eos, cap 30k tokens; streams lossy UTF-8 text and writes SVG file directly | generates a valid `<svg>` from real vectors on a dev box | **done in asm**: `bin/decoder model.uvs prompt.bin tokens.bin MAX_NEW [options]`; greedy default (`--temperature 0`, `--greedy`), `--temperature T`, `--top-p P`, `--no-repeat-ngram N` (N=1/2/3, vector slots tracked as `<image>`), `--seed S`, EOS stop, hard 30000-token cap; `--tok UVT1 --text out.txt --svg out.svg --skip-special` streams resolved UTF-8 and the first `<svg>...</svg>` span with raw syscalls. `tests/m5test.py`: **11/11 PASS**; real q8_0 circles test previously generated valid 218-token SVG ending on EOS (new streaming path verified on tiny model + real UVT1) |
| M6 | Real-weight parity: convert `baidu/Unlimited-SVG` decoder to q8_0/q4_0, run on recorded prompts; golden logits from HF (eager attention, bf16) on the same inputs | top-1 agrees, top-5 overlap > 0.999, logit cosine > 0.999; q4_0 slightly worse than q8_0 | **partly done**: real checkpoint converted to `uvs/decoder-q8.uvs` (2236 tensors, 3.12 GB) and run end-to-end; HF golden logits on identical inputs still todo (needs GPU/extra RAM) |
| M7 | Performance + GPU: 4-thread AVX2 (or AVX-512) decode, then SM86 SASS kernels following `llm.asm/00-engine` (MoE GEMV grouped by expert, split-K attention, HMMA prefill, KV in fp16, weights resident in 24 GB VRAM) | tok/s on RTX 3090 with q4_0 weights; 30k-token budget in minutes | todo |

Real end-to-end result (2026-12-21): `assets/circles.png` (2048²) → Part A reference
(1057×1280 vectors) → `bin/decoder` q8_0 greedy → 218 tokens → EOS. Generated SVG reproduces
the three overlapping circles with the expected colours and centres; output in
`output/e2e-circles/output.svg` (well-formed XML). Runtime on 2 CPU cores: Part A 2048
≈ 7 min, decoder prefill 1060 positions ≈ 2 min, 218 generated tokens ≈ 25 s.

### Known limitations at M2 (deliberate, fixed in M3)

* `run_decoder.c` uses libc (`fopen`, `mmap`, `cosf/sinf/expf` for attention scores and
  RoPE) — this is the temporary host harness. All hot ops (matvec, norms, activations,
  router, argmax) are already the NASM kernels.
* Attention is O(L²) scalar; for L = 1057 image + prompt tokens, prefill is still fast
  (≈ 1.1 M score dot products per layer per head...) but the production engine will
  use the asm kernel + KV cache.
* q4_0/q8_0 are simple block formats (see `docs/uvs-format.md`); no K-quants yet.

### Open items / risks

1. **Golden logits**: M6 still needs a GPU host (or >20 GB RAM) to generate HF reference
   logits on identical real vectors. Real-file conversion and end-to-end generation are
   now done here.
2. **Own tokenizer (M4): done** — `tools/make_tok.py` packs `UVT1`; `bin/tokenizer`
   encodes/decodes in freestanding NASM; `make_prompt.py`, `detok.py`, `svg_extract.py`
   and `e2e.py` use it (13/13 toktest).
3. **Prompt tokenisation check**: `" SVG:"` with `add_special_tokens=False` gave
   `[125430, 28]`; keep a golden id list for M4 tests.
4. **MoE tie-breaking / top-k order**: `torch.topk` order is not part of the output sum;
   our `uvs_topk` picks first-index on ties (numpy ref does the same).
5. **Part A cpu reference**: `tools/partA_torch.py` is PyTorch + safetensors, not yet
   standalone NASM; at 2048 SAM global attention is query-chunked to fit 12 GB RAM.

## Part A status (DeepEncoder)

| id | deliverable | notes |
|----|-------------|-------|
| A0 | Image decode + preprocess | Pad/resize long edge 2048 on gray (127,127,127), bicubic, flatten alpha on white, RGB ∈ [-1,1] (`mean=std=0.5`), NCHW. **done in `tools/partA_torch.py` (PyTorch host)**; pure-asm PNG/JPEG decode still todo. |
| A1 | SAM-ViT-B | patch embed 16×16 stride 16 (768); abs pos embed bicubic-interpolated; 12 blocks, 12 heads, LayerNorm eps 1e-6, MLP 4×; windowed attention 14×14 except global at layers 2,5,8,11; decomposed rel-pos bias (`rel_pos_h`, `rel_pos_w`, linear-resized when grid grows); neck 1×1→LN2d→3×3→LN2d→`net_2` s2→`net_3` s2 → 32×32×1024 at 2048². **done in CPU reference** (global attention query-chunked for RAM). |
| A2 | CLIP-L/14 transformer | consumes SAM 1024-dim grid (patch conv unused): prepend class embedding, pos-embed bicubic interp (16×16 → 32×32), pre-LN eps 1e-5, 24 layers, 16 heads, 1024 wide, MLP 4096, quick-GELU; drop cls. **done in CPU reference**. |
| A3 | Concat + projector + contract | concat CLIP (1024) + SAM neck (1024) → 2048; projector linear 2048→1280 (+bias); reshape 32×32×1280; append `image_newline` per row (32) and `view_seperator` → **1057×1280**. **done in CPU reference**; verified end-to-end into `bin/decoder`. |
| A4 | Pure-NASM + GPU kernels | same ladder as Part B; vision weights BF16 ~0.4 B params (≈0.8 GB), keep conv/matmuls in fp32/bf16 on GPU. | todo |

See `docs/partA-vision.md` for the verified tensor map and function notes.
