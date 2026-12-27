#!/usr/bin/env python3
"""Per-kernel parity: numpy vs asm kernels via build/ktest (layout mirrored in tests/ktest.c)."""
import os
import subprocess
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import uvs

rng = np.random.default_rng(99)
x = (rng.standard_normal(64) * 0.5).astype(np.float32)
W = (rng.standard_normal((17, 64)) * 0.2).astype(np.float32)
wq8 = uvs.quant_q8_0(W)
wq4 = uvs.quant_q4_0(W)
wq4x = uvs.quant_q4_0x(W)
g = (rng.standard_normal(96) * 1.5).astype(np.float32)
u = rng.standard_normal(96).astype(np.float32)
rl = (rng.standard_normal(8) * 1.5).astype(np.float32)
emb = rng.standard_normal((10, 64)).astype(np.float32)
embq8 = uvs.quant_q8_0(emb[:2])

os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
with open(os.path.join(ROOT, "build", "kt_in.bin"), "wb") as f:
    for a in (x, W):
        f.write(a.tobytes())
    f.write(wq8)
    f.write(wq4)
    f.write(wq4x)
    f.write(g.tobytes())
    f.write(u.tobytes())
    f.write(rl.tobytes())
    f.write(emb.tobytes())
    f.write(embq8)

subprocess.run([os.path.join(ROOT, "bin", "ktest")], check=True, cwd=ROOT)
b = open(os.path.join(ROOT, "build", "kt_out.bin"), "rb").read()

def f32(n):
    global off
    a = np.frombuffer(b, dtype=np.float32, count=n, offset=off).copy(); off += 4 * n
    return a

off = 0
y_f32 = f32(17); y_q8 = f32(17); y_q4 = f32(17); y_q4x = f32(17)
rms = f32(64); sl = f32(96); sm = f32(8)
idx = np.frombuffer(b, dtype=np.uint32, count=3, offset=off).copy(); off += 12
wt = f32(3)
e1 = f32(64); e2 = f32(64)
am = int(np.frombuffer(b, dtype=np.uint64, count=1, offset=off)[0])

def softmax(a):
    a = a - a.max(); e = np.exp(a); return e / e.sum()

ref = {}
ref["gemv_f32"] = (y_f32, W @ x)
ref["gemv_q8_0"] = (y_q8, uvs.dequant_q8_0(wq8, (17, 64)) @ x)
ref["gemv_q4_0"] = (y_q4, uvs.dequant_q4_0(wq4, (17, 64)) @ x)
# q4_0x quantizes activations per 64-weight unit to int8 with amax/127 (no clip)
def q4x_act(x):
    amax = float(np.abs(x).max())
    d = np.float32(amax / 127.0) if amax > 0 else np.float32(1e-8)
    q = np.rint(x / d).clip(-127, 127)
    return (q * d).astype(np.float32)
ref["gemv_q4_0x"] = (y_q4x, uvs.dequant_q4_0x(wq4x, (17, 64)) @ q4x_act(x))
ref["rmsnorm"] = (rms, x * (1.0 / np.sqrt(np.mean(x * x) + 1e-6)) * W[0])
ref["silu_mul"] = (sl, (g / (1 + np.exp(-g))) * u)
ref["softmax"] = (sm, softmax(rl.astype(np.float64)).astype(np.float32))
ti = np.argsort(-rl, kind="stable")[:3]
ref["topk_idx"] = (idx.astype(np.int64), ti.astype(np.int64))
ref["topk_wt"] = (wt, np.sort(rl)[::-1][:3] if False else rl[ti])
ref["embed_f32"] = (e1, emb[5])
ref["embed_q8"] = (e2, uvs.dequant_q8_0(embq8, (2, 64))[1])
ref["argmax"] = (np.array([am]), np.array([int(rl.argmax())]))

ok = True
for k, (got, exp) in ref.items():
    got = np.asarray(got, dtype=np.float64); exp = np.asarray(exp, dtype=np.float64)
    if k in ("topk_idx", "argmax"):
        d = 0.0 if np.array_equal(got, exp) else 9.0
    else:
        d = float(np.abs(got - exp).max())
    tol = 0.0 if k in ("topk_idx", "argmax") else (2e-3 if k in ("gemv_q4_0x",) else 2e-3)
    p = d <= tol
    ok &= p
    print(f"{'PASS' if p else 'FAIL'} {k:12s} max|diff|={d:.3e}")
sys.exit(0 if ok else 1)
