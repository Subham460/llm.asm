#!/usr/bin/env python3
"""End-to-end Unlimited-SVG run with the bare-metal decoder.

  image -> Part A (DeepEncoder, CPU reference) -> vectors(.npy)
        -> prompt.bin -> bin/decoder (pure NASM) -> u32 tokens
        -> tokenizer decode -> output.txt / output.svg

Usage:
  python3 tools/e2e.py --image assets/circles.png \
      --safetensors /content/weights/model.safetensors \
      --uvs uvs/decoder-q8.uvs --size 2048 --max-new 4096 \
      --out-dir build/e2e-circles
"""
import argparse
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"  ({time.time() - t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--safetensors", required=True)
    ap.add_argument("--uvs", required=True)
    ap.add_argument("--tokenizer", default="/content/weights/tokenizer.json")
    ap.add_argument("--size", type=int, default=2048,
                    help="Part A square input size (1024 -> 273 vectors, 2048 -> 1057)")
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--suffix", default=" SVG:")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "build", "e2e"))
    ap.add_argument("--reuse-vectors", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    vec = os.path.join(a.out_dir, "vectors.npy")
    prompt = os.path.join(a.out_dir, "prompt.bin")
    tokens = os.path.join(a.out_dir, "tokens.bin")
    txt = os.path.join(a.out_dir, "output.txt")
    svg_path = os.path.join(a.out_dir, "output.svg")
    decoder = os.path.join(ROOT, "bin", "decoder")

    if not (a.reuse_vectors and os.path.exists(vec)):
        run([sys.executable, os.path.join(HERE, "partA_torch.py"),
             "--model", a.safetensors, "--image", a.image,
             "--size", str(a.size), "--out", vec])
    run([sys.executable, os.path.join(HERE, "make_prompt.py"),
         "--vectors", vec, "--tokenizer", a.tokenizer,
         "--suffix", a.suffix, "--out", prompt])
    run([decoder, a.uvs, prompt, tokens, str(a.max_new)])
    run([sys.executable, os.path.join(HERE, "detok.py"),
         tokens, "--tokenizer", a.tokenizer, "--out", txt])

    raw = open(txt, encoding="utf-8").read()
    m = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
    if m:
        open(svg_path, "w", encoding="utf-8").write(m.group())
        print(f"wrote {svg_path} ({len(m.group())} chars)")
        import xml.etree.ElementTree as ET
        ET.fromstring(m.group())
        print("SVG is well-formed XML")
    else:
        print("no complete <svg>...</svg> found in output.txt")


if __name__ == "__main__":
    main()
