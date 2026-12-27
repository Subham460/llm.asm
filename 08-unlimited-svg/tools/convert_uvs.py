#!/usr/bin/env python3
"""Convert baidu/Unlimited-SVG safetensors -> UVS1 for the bare-metal decoder.

Only the files listed in the safetensors index (or a single .safetensors) are read.
Part 2 (decoder) needs:
    model.embed_tokens.weight, model.norm.weight, lm_head.weight,
    model.layers.{N}.input_layernorm.weight, post_attention_layernorm.weight,
    self_attn.{q,k,v,o}_proj.weight, mlp.{gate,up,down}_proj.weight (layer 0),
    mlp.gate.weight + mlp.experts.{E}.{gate,up,down}_proj.weight
    + mlp.shared_experts.{gate,up,down}_proj.weight (layers 1..11),
    model.image_newline, model.view_seperator  (part of the vector contract)

Usage:
  convert_uvs.py --in /path/model.safetensors --out model.uvs --part decoder --dtype q8_0
  convert_uvs.py --in /path/dir --out all.uvs --part all --dtype q8_0
  convert_uvs.py --synth tiny.uvs --dtype q8_0
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uvs

DECODER_PREFIXES = (
    "model.embed_tokens.", "model.norm.", "lm_head.",
    "model.layers.", "model.image_newline", "model.view_seperator",
)
VISION_PREFIXES = ("model.sam_model.", "model.vision_model.", "model.projector.")


def want(name, part):
    if part == "all":
        return True
    is_dec = name.startswith(DECODER_PREFIXES)
    is_vis = name.startswith(VISION_PREFIXES)
    if part == "decoder":
        return is_dec
    if part == "vision":
        return is_vis
    raise ValueError(part)


def iter_safetensors(path):
    """Yield (name, ndarray f32/f32-like) from a single .safetensors file."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
    hdr.pop("__metadata__", None)
    with open(path, "rb") as f:
        for name, info in hdr.items():
            dt = info["dtype"]
            shape = tuple(info["shape"])
            a, b = info["data_offsets"]
            f.seek(base + a)
            raw = f.read(b - a)
            if dt == "BF16":
                u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
                arr = u.view(np.float32).reshape(shape)
            elif dt == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
            elif dt == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
            else:
                raise ValueError(f"{name}: unsupported dtype {dt}")
            yield name, arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", help=".safetensors file or dir with model.safetensors.index.json")
    ap.add_argument("--out")
    ap.add_argument("--part", default="decoder", choices=["decoder", "vision", "all"])
    ap.add_argument("--dtype", default="q8_0", choices=["f32", "q8_0", "q4_0", "q4_0x", "bf16", "f16"])
    ap.add_argument("--keep-1d", default="f32", choices=["f32", "bf16", "f16"],
                    help="storage for 1-D tensors (norms, router is 2-D so it is quantized)")
    ap.add_argument("--synth", help="write a tiny synthetic model instead (no --in needed)")
    args = ap.parse_args()

    if args.synth:
        import make_synth
        make_synth.build(args.synth, args.dtype)
        uvs.write_cfg(args.synth, __import__("make_synth").CFG)
        return

    if not args.inp or not args.out:
        ap.error("--in and --out required (or --synth OUT)")
    files = []
    if os.path.isdir(args.inp):
        for fn in sorted(os.listdir(args.inp)):
            if fn.endswith(".safetensors"):
                files.append(os.path.join(args.inp, fn))
    else:
        files.append(args.inp)

    dtype = {"f32": uvs.F32, "q8_0": uvs.Q8_0, "q4_0": uvs.Q4_0, "q4_0x": uvs.Q4_0X,
             "bf16": uvs.BF16, "f16": uvs.F16}[args.dtype]
    keep1d = {"f32": uvs.F32, "bf16": uvs.BF16, "f16": uvs.F16}[args.keep_1d]

    # pass 1: read only safetensors headers -> choose dtype + compute layout
    plan = []          # (name, shape, dtype)
    t0 = time.time()
    for fp in files:
        with open(fp, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        hdr.pop("__metadata__", None)
        for name, info in hdr.items():
            if not want(name, args.part):
                continue
            shape = tuple(int(x) for x in info["shape"])
            d = keep1d if len(shape) == 1 else dtype
            if name == "model.embed_tokens.weight" and d in (uvs.Q4_0, uvs.Q4_0X):
                d = uvs.Q8_0   # embedding lookup kernel supports f32/q8_0 only
            if d == uvs.Q4_0X and shape[-1] % 64 != 0:
                print(f"  note: {name} last dim {shape[-1]} not %64, storing q8_0/f32")
                d = uvs.Q8_0 if shape[-1] % 32 == 0 else uvs.F32
            elif d in (uvs.Q8_0, uvs.Q4_0) and shape[-1] % 32 != 0:
                print(f"  note: {name} last dim {shape[-1]} not %32, storing f32")
                d = uvs.F32
            plan.append((name, shape, d))
    if not plan:
        raise SystemExit("no tensors matched")
    plan.sort(key=lambda t: t[0])

    off = uvs.TABLE_OFF + uvs.ENTRY_SIZE * len(plan)
    entries = []
    for name, shape, d in plan:
        nb = uvs.nbytes_for(shape, d)
        off += (-off) % 64
        entries.append((name, shape, d, off, nb))
        off += nb
    file_size = off

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as out:
        flags = 1 if any(e[2] in (uvs.Q8_0, uvs.Q4_0, uvs.Q4_0X) for e in entries) else 0
        out.write(uvs.HDR.pack(uvs.MAGIC, uvs.VERSION, len(entries), uvs.TABLE_OFF,
                               0, flags, file_size, b"\0" * 24))
        for name, shape, d, o, nb in entries:
            dims = list(shape) + [0] * (4 - len(shape))
            out.write(uvs.ENT.pack(name.encode(), d, len(shape), *dims, o, nb, 0, 0))
        out.truncate(file_size)

        # pass 2: stream one tensor at a time, quantize, seek-write at its slot
        where = {e[0]: e for e in entries}
        seen = 0
        for fp in files:
            for name, arr in iter_safetensors(fp):
                if name not in where:
                    continue
                _, shape, d, o, nb = where[name]
                raw = uvs.encode_tensor(arr.astype(np.float32), d)
                assert len(raw) == nb, (name, len(raw), nb)
                out.seek(o)
                out.write(raw)
                seen += 1
                if seen % 64 == 0:
                    print(f"  wrote {seen}/{len(entries)} tensors ({time.time()-t0:.1f}s)", flush=True)

    meta = {
        "magic": "UVS1", "version": uvs.VERSION, "file_size": file_size,
        "tensors": [{"name": n, "shape": list(sh), "dtype": uvs.DTYPE_NAMES[d],
                     "offset": o, "nbytes": nb} for n, sh, d, o, nb in entries],
    }
    with open(args.out + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    uvs.write_cfg(args.out, dict(
        hidden=1280, n_layers=12, n_heads=10, vocab=129280,
        dense_inter=6848, moe_inter=896, n_experts=64, top_k=6, n_shared=2,
        eps=1e-6, rope_theta=10000.0, norm_topk_prob=0, routed_scaling=1.0,
        hidden_act="silu",
    ))
    print(f"wrote {args.out}: {len(entries)} tensors, {file_size/1e6:.1f} MB, "
          f"dtype={args.dtype}, part={args.part}, {time.time()-t0:.1f}s")
    print(f"manifest: {args.out}.json")


if __name__ == "__main__":
    main()
