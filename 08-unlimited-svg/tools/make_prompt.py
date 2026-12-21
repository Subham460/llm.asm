#!/usr/bin/env python3
"""Build a decoder .prompt binary from Part A vectors (or plain token ids).

Prompt layout (docs/decoder-spec.md): u32 n_pos, then per position
  u32 kind, kind=0 -> u32 token_id; kind=1 -> f32[hidden] raw vector.

Matches baidu/Unlimited-SVG infer(): [bos] + image slots + tokenize(suffix).
Each image slot is either a raw vector (one row of the .npy) or the
<image> token id (128815) for an all-token prompt.

Tokenization is done by our freestanding NASM binary bin/tokenizer over a
packed UVT1 file; no HF `tokenizers` dependency.
"""
import argparse
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tokenize(binpath, uvt, text):
    if not text:
        return []
    with tempfile.TemporaryDirectory() as td:
        inp = os.path.join(td, "in")
        outp = os.path.join(td, "out")
        with open(inp, "wb") as f:
            f.write(text.encode("utf-8"))
        r = subprocess.run([binpath, uvt, "encode", inp, outp],
                           capture_output=True)
        if r.returncode != 0:
            raise SystemExit("tokenizer encode failed: " +
                             r.stderr.decode("utf-8", "replace"))
        raw = open(outp, "rb").read()
    if len(raw) % 4:
        raise SystemExit("tokenizer encode output length not multiple of 4")
    return list(struct.unpack(f"<{len(raw) // 4}I", raw))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", help=".npy [n_rows, hidden] from Part A")
    ap.add_argument("--tok", default=os.path.join(ROOT, "build", "tokenizer.uvt"),
                    help="UVT1 tokenizer file")
    ap.add_argument("--bin", default=os.path.join(ROOT, "bin", "tokenizer"),
                    help="tokenizer binary")
    ap.add_argument("--suffix", default=" SVG:")
    ap.add_argument("--bos", type=int, default=0)
    ap.add_argument("--image-token-id", type=int, default=128815)
    ap.add_argument("--image-slots", type=int, default=0,
                    help="number of <image> token slots (all-token prompt mode)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eos", action="store_true", help="append eos id to prompt")
    ap.add_argument("--ids", action="store_true",
                    help="ignore --vectors, write [bos]+tokenize(suffix) only")
    ap.add_argument("--extra-ids", default="",
                    help="comma separated ids appended after suffix")
    a = ap.parse_args()

    suffix_ids = tokenize(a.bin, a.tok, a.suffix)
    extra = [int(x) for x in a.extra_ids.split(",") if x.strip()] if a.extra_ids else []

    positions = []
    if a.bos >= 0:
        positions.append(("tok", a.bos))
    if a.vectors and not a.ids:
        if a.image_slots:
            raise SystemExit("--vectors and --image-slots are mutually exclusive")
        v = np.load(a.vectors).astype(np.float32)
        if v.ndim != 2:
            raise SystemExit(f"expected [n, hidden], got {v.shape}")
        positions += [("vec", row) for row in v]
    elif a.image_slots:
        positions += [("tok", a.image_token_id)] * a.image_slots
    for t in suffix_ids + extra:
        positions.append(("tok", t))
    if a.eos:
        positions.append(("tok", 1))

    with open(a.out, "wb") as f:
        f.write(struct.pack("<I", len(positions)))
        for kind, val in positions:
            if kind == "tok":
                f.write(struct.pack("<II", 0, val))
            else:
                f.write(struct.pack("<I", 1))
                f.write(np.asarray(val, dtype="<f4").tobytes())
    print(f"wrote {a.out}: {len(positions)} positions "
          f"({sum(1 for k, _ in positions if k == 'vec')} vectors, "
          f"suffix ids {suffix_ids})")


if __name__ == "__main__":
    main()
