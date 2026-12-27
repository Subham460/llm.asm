#!/usr/bin/env python3
"""Tiny random Unlimited-SVG decoder in the exact checkpoint naming scheme.

Same tensor names / roles as baidu/Unlimited-SVG, reduced dims so the whole
parity suite runs in milliseconds without downloading 6.7 GB:

    hidden 64, layers 2 (L0 dense inter 96, L1 MoE 8 experts top-2 + 1 shared
    of width 32), vocab 256, 4 heads x 16, rope theta 10000, eps 1e-6.

Writes <out>.uvs, <out>.uvs.json, <out>.cfg  and  <out>.tokens  (sample prompt).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uvs

CFG = dict(
    hidden=64, n_layers=2, n_heads=4, vocab=256,
    dense_inter=96, moe_inter=32, n_experts=8, top_k=2, n_shared=1,
    eps=1e-6, rope_theta=10000.0, norm_topk_prob=0, routed_scaling=1.0,
    hidden_act="silu",
)


def build(path, dtype_str="f32"):
    rng = np.random.default_rng(1234)
    c = CFG
    H, V = c["hidden"], c["vocab"]
    d = {"f32": uvs.F32, "q8_0": uvs.Q8_0, "q4_0": uvs.Q4_0, "q4_0x": uvs.Q4_0X,
         "f16": uvs.F16, "bf16": uvs.BF16}[dtype_str]
    tensors = []

    def mat(name, o, i, scale=0.08):
        dd = d
        if dd == uvs.Q4_0X and i % 64 != 0:
            dd = uvs.Q8_0
        tensors.append((name, (rng.standard_normal((o, i)) * scale).astype(np.float32), dd))

    def norm(name):
        tensors.append((name, (1.0 + 0.05 * rng.standard_normal(H)).astype(np.float32), uvs.F32))

    # embedding row lookup supports f32 and q8_0 only -> q4_0 models store the table as q8_0
    d_save = d
    if d in (uvs.Q4_0, uvs.Q4_0X):
        d = uvs.Q8_0
    mat("model.embed_tokens.weight", V, H)
    d = d_save
    norm("model.norm.weight")
    mat("lm_head.weight", V, H)
    tensors.append(("model.image_newline", (rng.standard_normal(H) * 0.05).astype(np.float32), uvs.F32))
    tensors.append(("model.view_seperator", (rng.standard_normal(H) * 0.05).astype(np.float32), uvs.F32))

    for l in range(c["n_layers"]):
        p = f"model.layers.{l}."
        norm(p + "input_layernorm.weight")
        norm(p + "post_attention_layernorm.weight")
        for k in ("q", "k", "v", "o"):
            mat(p + f"self_attn.{k}_proj.weight", H, H)
        if l < 1:
            mat(p + "mlp.gate_proj.weight", c["dense_inter"], H)
            mat(p + "mlp.up_proj.weight", c["dense_inter"], H)
            mat(p + "mlp.down_proj.weight", H, c["dense_inter"])
        else:
            mat(p + "mlp.gate.weight", c["n_experts"], H, scale=0.2)
            for e in range(c["n_experts"]):
                q = p + f"mlp.experts.{e}."
                mat(q + "gate_proj.weight", c["moe_inter"], H)
                mat(q + "up_proj.weight", c["moe_inter"], H)
                mat(q + "down_proj.weight", H, c["moe_inter"])
            si = c["moe_inter"] * c["n_shared"]
            q = p + "mlp.shared_experts."
            mat(q + "gate_proj.weight", si, H)
            mat(q + "up_proj.weight", si, H)
            mat(q + "down_proj.weight", H, si)

    tensors.sort(key=lambda t: t[0])
    meta = uvs.write_uvs(path, tensors)
    uvs.write_cfg(path, c)
    with open(path + ".tokens", "w") as f:
        f.write(" ".join(str(x) for x in rng.integers(1, V, size=6)))
    print(f"wrote {path}: {len(tensors)} tensors, {meta['file_size']/1e6:.2f} MB, dtype={dtype_str}")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "tiny.uvs"
    dt = sys.argv[2] if len(sys.argv) > 2 else "f32"
    build(out, dt)
