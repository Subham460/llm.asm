#!/usr/bin/env python3
"""Parity harness: numpy reference forward vs the NASM-kernel decoder (run_decoder).

  python3 tests/parity.py build/tiny-q8.uvs  [--tol 2e-3]
"""
import os
import struct
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import uvs


def read_cfg(path):
    cfg = {}
    with open(path) as f:
        for line in f:
            k, _, v = line.strip().partition("=")
            if k:
                cfg[k] = v
    return cfg


def silu(x):
    return x / (1.0 + np.exp(-x))


class Ref:
    def __init__(self, uvs_path):
        self.w = uvs.UVSFile(uvs_path)
        self.c = read_cfg(uvs_path + ".cfg")
        g = lambda k: float(self.c[k])
        self.H = int(g("hidden"))
        self.n_layers = int(g("n_layers"))
        self.n_heads = int(g("n_heads"))
        self.vocab = int(g("vocab"))
        self.eps = g("eps")
        self.theta = g("rope_theta")
        self.n_exp = int(g("n_experts"))
        self.top_k = int(g("top_k"))
        self.norm_topk = int(g("norm_topk_prob"))
        self.rscale = g("routed_scaling")
        self.hd = self.H // self.n_heads

    def t(self, name):
        return self.w.get(name).astype(np.float32)

    def rmsnorm(self, x, w):
        return (x * (1.0 / np.sqrt(np.mean(x * x) + self.eps))).astype(np.float32) * w

    def rope(self, x, pos):
        """x: [n_heads, hd]"""
        half = self.hd // 2
        inv = np.power(np.float32(self.theta), (-2.0 * np.arange(half) / self.hd).astype(np.float32))
        ang = np.float32(pos) * inv
        c = np.cos(ang).astype(np.float32)
        s = np.sin(ang).astype(np.float32)
        x0 = x[:, :half].copy()
        x1 = x[:, half:].copy()
        out = np.empty_like(x)
        out[:, :half] = x0 * c - x1 * s
        out[:, half:] = x1 * c + x0 * s
        return out

    def mlp(self, x, prefix):
        g = self.t(prefix + "gate_proj.weight")
        u = self.t(prefix + "up_proj.weight")
        d = self.t(prefix + "down_proj.weight")
        return d @ (silu(g @ x) * (u @ x))

    def forward(self, inputs):
        """inputs: list of ('tok', id) or ('vec', f32[H]) -> last-position logits"""
        H = self.H
        X = np.zeros((len(inputs), H), dtype=np.float32)
        emb = self.t("model.embed_tokens.weight")
        for p, (kind, v) in enumerate(inputs):
            X[p] = emb[v] if kind == "tok" else np.asarray(v, dtype=np.float32)
        nhr = self.n_heads
        K = [np.zeros((len(inputs), nhr, self.hd), dtype=np.float32) for _ in range(self.n_layers)]
        V = [np.zeros((len(inputs), nhr, self.hd), dtype=np.float32) for _ in range(self.n_layers)]
        for p in range(len(inputs)):
            x = X[p]
            for l in range(self.n_layers):
                pre = f"model.layers.{l}."
                h = self.rmsnorm(x, self.t(pre + "input_layernorm.weight"))
                q = (self.t(pre + "self_attn.q_proj.weight") @ h).reshape(nhr, self.hd)
                k = (self.t(pre + "self_attn.k_proj.weight") @ h).reshape(nhr, self.hd)
                v = (self.t(pre + "self_attn.v_proj.weight") @ h).reshape(nhr, self.hd)
                q = self.rope(q, p)
                k = self.rope(k, p)
                K[l][p] = k
                V[l][p] = v
                s = np.einsum("hd,thd->ht", q, K[l][: p + 1]).astype(np.float32) * np.float32(1.0 / np.sqrt(self.hd))
                s = s - s.max(axis=-1, keepdims=True)
                a = np.exp(s)
                a = a / a.sum(axis=-1, keepdims=True)
                o = np.einsum("ht,thd->hd", a.astype(np.float32), V[l][: p + 1]).reshape(H)
                x = x + (self.t(pre + "self_attn.o_proj.weight") @ o)
                h = self.rmsnorm(x, self.t(pre + "post_attention_layernorm.weight"))
                if f"model.layers.{l}.mlp.gate.weight" not in self.w.index:
                    y = self.mlp(h, pre + "mlp.")
                else:
                    rl = self.t(pre + "mlp.gate.weight") @ h
                    rl = rl - rl.max()
                    rp = np.exp(rl)
                    rp = rp / rp.sum()
                    idx = np.argsort(-rp, kind="stable")[: self.top_k]
                    wt = rp[idx].astype(np.float32)
                    if self.norm_topk:
                        wt = wt / (wt.sum() + np.float32(1e-20)) * np.float32(self.rscale)
                    else:
                        wt = wt * np.float32(self.rscale)
                    y = np.zeros(H, dtype=np.float32)
                    for t, e in enumerate(idx):
                        y = y + wt[t] * self.mlp(h, pre + f"mlp.experts.{int(e)}.")
                    y = y + self.mlp(h, pre + "mlp.shared_experts.")
                x = x + y
        last = x  # linear shortcut into X[p]: x is the final hidden state here
        xn = self.rmsnorm(last, self.t("model.norm.weight"))
        return (self.t("lm_head.weight") @ xn).astype(np.float32)


def write_prompt(path, inputs, H):
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(inputs)))
        for kind, v in inputs:
            if kind == "tok":
                f.write(struct.pack("<II", 0, int(v)))
            else:
                f.write(struct.pack("<I", 1))
                f.write(np.asarray(v, dtype=np.float32).tobytes())


def main():
    uvs_path = sys.argv[1]
    tol = 2e-3
    if "--tol" in sys.argv:
        tol = float(sys.argv[sys.argv.index("--tol") + 1])
    binname = "run_decoder"
    if "--bin" in sys.argv:
        binname = sys.argv[sys.argv.index("--bin") + 1]
    binpath = binname if os.path.isabs(binname) or "/" in binname else os.path.join(ROOT, "bin", binname)
    ref = Ref(uvs_path)
    rng = np.random.default_rng(7)
    work = os.path.join(ROOT, "build")
    os.makedirs(work, exist_ok=True)

    cases = {
        "tokens-L4": [("tok", int(t)) for t in rng.integers(1, ref.vocab, size=4)],
        "tokens-L6": [("tok", int(t)) for t in rng.integers(1, ref.vocab, size=6)],
        "mixed-vec+tok": [("tok", 5), ("vec", (rng.standard_normal(ref.H) * 0.1).astype(np.float32)),
                          ("tok", 17), ("vec", (rng.standard_normal(ref.H) * 0.1).astype(np.float32)),
                          ("tok", 3)],
    }
    ok = True
    for name, inputs in cases.items():
        pp = os.path.join(work, name + ".prompt")
        op = os.path.join(work, name + ".logits")
        write_prompt(pp, inputs, ref.H)
        subprocess.run([binpath, uvs_path, pp, op], check=True, stderr=subprocess.DEVNULL)
        got = np.fromfile(op, dtype=np.float32)
        exp = ref.forward(inputs)
        diff = np.abs(got - exp)
        am_g, am_e = int(got.argmax()), int(exp.argmax())
        passed = (diff.max() <= tol) and (am_g == am_e)
        ok &= passed
        print(f"[{'PASS' if passed else 'FAIL'}] {name:16s} max|diff|={diff.max():.3e} "
              f"mean|diff|={diff.mean():.3e} argmax got={am_g} exp={am_e}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
