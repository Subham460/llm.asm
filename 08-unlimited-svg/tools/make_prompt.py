#!/usr/bin/env python3
"""Build a decoder .prompt binary from Part A vectors (or plain token ids).

Prompt layout (docs/decoder-spec.md): u32 n_pos, then per position
  u32 kind, kind=0 -> u32 token_id; kind=1 -> f32[hidden] raw vector.

Matches baidu/Unlimited-SVG infer(): [bos] + image slots + tokenize(suffix).
Each image slot is either a raw vector (one row of the .npy) or the
<image> token id (128815) for an all-token prompt.
"""
import argparse
import struct
import sys

import numpy as np
from tokenizers import Tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", help=".npy [n_rows, hidden] from Part A")
    ap.add_argument("--tokenizer", default="/content/weights/tokenizer.json")
    ap.add_argument("--suffix", default=" SVG:")
    ap.add_argument("--bos", type=int, default=0)
    ap.add_argument("--image-token-id", type=int, default=128815)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eos", action="store_true", help="append eos id to prompt")
    ap.add_argument("--ids", action="store_true",
                    help="ignore --vectors, write [bos]+tokenize(suffix) only")
    ap.add_argument("--extra-ids", default="", help="comma separated ids appended after suffix")
    a = ap.parse_args()

    tok = Tokenizer.from_file(a.tokenizer)
    suffix_ids = tok.encode(a.suffix, add_special_tokens=False).ids if a.suffix else []
    extra = [int(x) for x in a.extra_ids.split(",") if x.strip()] if a.extra_ids else []

    positions = []
    if a.bos >= 0:
        positions.append(("tok", a.bos))
    if a.vectors:
        v = np.load(a.vectors).astype(np.float32)
        if v.ndim != 2:
            raise SystemExit(f"expected [n, hidden], got {v.shape}")
        positions += [("vec", row) for row in v]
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
          f"({sum(1 for k, _ in positions if k == 'vec')} vectors, suffix ids {suffix_ids})")


if __name__ == "__main__":
    main()
