#!/usr/bin/env python3
"""Decode generated u32 token ids (from bin/decoder ... MAX_NEW) to text.

Uses our freestanding tokenizer binary over a packed UVT1 file; no HF
`tokenizers` dependency.
"""
import argparse
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids")
    ap.add_argument("--tok", default=os.path.join(ROOT, "build", "tokenizer.uvt"),
                    help="UVT1 tokenizer file")
    ap.add_argument("--bin", default=os.path.join(ROOT, "bin", "tokenizer"),
                    help="tokenizer binary")
    ap.add_argument("--skip-special", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    raw = open(a.ids, "rb").read()
    n = len(raw) // 4
    # Pass the raw u32 stream through unchanged (bin/tokenizer validates it).
    with tempfile.TemporaryDirectory() as td:
        outp = os.path.join(td, "out")
        cmd = [a.bin, a.tok, "decode", a.ids, outp]
        if a.skip_special:
            cmd.append("--skip-special")
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0:
            sys.stderr.write(r.stderr.decode("utf-8", "replace"))
            return r.returncode
        data = open(outp, "rb").read()
    if a.out:
        with open(a.out, "wb") as f:
            f.write(data)
    text = data.decode("utf-8")
    print(f"{n} tokens, {len(text)} chars")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
