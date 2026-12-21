#!/usr/bin/env python3
"""Decode generated u32 token ids (from bin/decoder ... MAX_NEW) to text."""
import argparse
import struct

from tokenizers import Tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids")
    ap.add_argument("--tokenizer", default="/content/weights/tokenizer.json")
    ap.add_argument("--skip-special", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    raw = open(a.ids, "rb").read()
    n = len(raw) // 4
    ids = list(struct.unpack(f"<{n}I", raw[:n * 4]))
    tok = Tokenizer.from_file(a.tokenizer)
    text = tok.decode(ids, skip_special_tokens=a.skip_special)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text)
    print(f"{n} tokens, {len(text)} chars")
    print(text)


if __name__ == "__main__":
    main()
