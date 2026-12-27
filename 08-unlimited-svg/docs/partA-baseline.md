# Part A CPU baseline (raw, unoptimized)

Measured on 2026-12-27 from `unlimited-svg-asm` (`b0c77a0`) on this CPU sandbox.
This is a **baseline only**: no Part A math, decoder, tokenizer or sampler code was
changed. The harness is `tools/partA_bench.py`, which calls the existing reference
functions in `tools/partA_torch.py` and splits the wall time at their boundaries.

## TL;DR

At the production **2048 × 2048** contract (`vectors.npy` is `[1057, 1280]` float32):

| Stage | Wall time | CPU time (both threads) |
|---|---:|---:|
| Load 476 vision tensors (1.605 GB as f32) from safetensors | **1.92 s** | 3.55 s |
| Preprocess image (RGBA→RGB, pad, bicubic, normalize, NCHW) | **0.46 s** | 0.49 s |
| SAM-ViT-B (patch embed, 12 blocks, neck, net_2/net_3) | **342.18 s** | 496.31 s |
| CLIP-L/14 (24 layers, 1025 tokens incl. cls) | **17.55 s** | 26.97 s |
| concat + projector + `image_newline` + `view_seperator` | **0.19 s** | 0.19 s |
| Save `vectors.npy` (5,411,840 bytes) | **0.008 s** | 0.008 s |
| **One image → vectors on disk (load excluded, same process)** | **360.39 s (6.01 min)** | 523.97 s |
| **Harness wall from load through meta write (load + run + meta)** | **362.40 s (6.04 min)** | 529.70 s |

Peak RSS for the 2048 pass: **2.88 GiB**. SAM accounts for **94.9%** of the image→vectors
wall time, CLIP for **4.9%**; export/save is negligible. The run used 523.97 s of CPU
time over 360.39 s of wall time, i.e. **1.45 cores on average** (72.7% of the two-vCPU
capacity), so from the baseline alone there is also scheduling/parallel-efficiency
headroom on top of algorithmic work.

The native 1024 × 1024 contract (`[273, 1280]` float32) is included for scale:

| Run (same process, weights loaded once) | Wall total | SAM | CLIP | Peak RSS |
|---|---:|---:|---:|---:|
| 1024 run 0 (first, includes warm-up effects) | 41.74 s | 38.34 s | 3.21 s | 2.47 GiB |
| 1024 run 1 | 37.77 s | 33.47 s | 4.24 s | 2.47 GiB |
| 1024 run 2 | 38.13 s | 32.38 s | 5.68 s | 2.47 GiB |
| Weight load (once) | 1.19 s | | | |

Steady-state 1024 is about **37.8 s**; 2048 costs roughly **9.5×** that because the four
global SAM attention layers grow quadratically (4096 → 16384 tokens, 16× attention work)
and CLIP's token count grows 4× (257 → 1025, 16× attention work).

## Environment

- CPU: Intel Xeon @ 2.20 GHz, **2 vCPUs**, AVX2/FMA/F16C, **no GPU** (`COLAB_GPU=` empty).
- RAM: 12 GiB; OS: Linux 6.6 x86-64 (Colab CPU container).
- PyTorch `2.14.1+cpu`, Python 3.13.18, `torch.set_num_threads(2)` (the reference's
  default), inter-op threads 1.
- Checkpoint: `baidu/Unlimited-SVG` `model-00001-of-000001.safetensors`
  (6,672,547,088 bytes), freshly downloaded and still in page cache; the 1.605 GB of
  vision tensors are loaded and converted to float32 by `load_vision_weights`.
- Input: `assets/circles.png` (1024 × 1024 RGB, 9,496 bytes), padded to a square gray
  (127) canvas for each `--size`, exactly like the HF card's
  `ImageOps.pad(..., (2048, 2048), BICUBIC, color=(127,127,127))` path, then
  `(x/255 - 0.5)/0.5`.
- `torch.inference_mode()` for the forward pass, as in `partA_torch.main`.

## Reproduce

```sh
cd 08-unlimited-svg
python3 tools/partA_bench.py --model /content/weights/model.safetensors \
    --image assets/circles.png --size 2048 \
    --out-dir output/partA-baseline/size2048 --label raw-baseline-2048

# 1024 contract, 3 timed passes, weights loaded once:
python3 tools/partA_bench.py --model /content/weights/model.safetensors \
    --image assets/circles.png --size 1024 --repeat 3 \
    --out-dir output/partA-baseline/size1024 --label raw-baseline-1024
```

Each `<out-dir>/meta.json` records every stage's wall and CPU time, peak RSS, thread
count, Torch version, vector shape/range and SHA-256. `vectors.npy` in the same directory
is the Part A → Part B handoff artifact.

## Handoff to Part B

After the 2048 run:

- `output/partA-baseline/size2048/vectors.npy`: `float32[1057, 1280]`, 5,411,840 bytes,
  SHA-256 `0476895a9cc66464a5e69d2f509ec052da02e365fdb6f4719a2c5d4c347cbef7`,
  range `[-5.876756, 3.700284]`, mean `-0.0055614`. The `.npy` file is 5,411,968 bytes
  on disk (128-byte header + 5,411,840 payload bytes).
- This is the same `1057 × 1280` contract as `tools/e2e.py --size 2048`: 32 rows ×
  32 image vectors + `image_newline`, then `view_seperator`. Feed it directly to
  `tools/make_prompt.py --vectors …` or read the `.npy` payload (128-byte header + C-order
  little-endian f32 rows) from an engine.
- The 1024 run writes `output/partA-baseline/size1024/vectors.npy`
  (`float32[273, 1280]`, SHA-256
  `53facd3715b0ffaa680e33057334e872ded46456c8f8b1ec39c7df4a1e7b460c`), useful for
  faster iteration.
- Machine-readable records: `output/partA-baseline/size2048/meta.json` and
  `output/partA-baseline/size1024/meta.json`. The `.npy` handoff files are gitignored
  (regenerate with the command above); a copy is kept outside the repo at
  `/content/partA-handoff/` for the Part B agent.

No decoder-side file was modified and no `bin/decoder` or `uvs/decoder-q8.uvs` build was
touched by this baseline.

## Baseline caveats / what is not claimed

- This is PyTorch CPU reference code, not NASM/AVX2/GPU. It is the raw "before" number.
- Only one 2048 pass was timed (plus three 1024 passes in one process); expect run-to-run
  spread from the 2-vCPU scheduler (the 1024 passes varied by ~10%). Re-run the command
  above on an idle machine before comparing optimizations.
- Page cache was warm after download, so the 1–2 s weight load is not a cold-disk number;
  image preprocessing is host PIL/NumPy and is not part of the core vision kernels.
- "Export" is only `np.save`; it does not include git, network transfer, or building a
  decoder prompt (tokenizer suffix).
