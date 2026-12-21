#!/usr/bin/env python3
"""M4 tests: own NASM tokenizer/detokenizer vs HF `tokenizers` oracle.

Design/test plan: docs/tokenizer-spec.md.  The `tokenizers` package is imported
here only as the golden oracle; production tools use bin/tokenizer + UVT1.
"""
import argparse
import json
import os
import random
import struct
import subprocess
import sys
import tempfile

import numpy as np
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_JSON = "/content/weights/tokenizer.json"

results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    return bool(cond)


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, **kw)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=DEFAULT_JSON)
    ap.add_argument("--uvt", default=os.path.join(ROOT, "build", "tokenizer.uvt"))
    ap.add_argument("--bin", default=os.path.join(ROOT, "bin", "tokenizer"))
    return ap.parse_args()


def encode_own(binpath, uvt, text, work):
    inp = os.path.join(work, "enc.in")
    outp = os.path.join(work, "enc.out")
    with open(inp, "wb") as f:
        f.write(text.encode("utf-8") if isinstance(text, str) else text)
    r = run([binpath, uvt, "encode", inp, outp])
    if r.returncode != 0:
        return None, r.stderr.decode("utf-8", "replace")
    raw = open(outp, "rb").read()
    if len(raw) % 4:
        return None, "output length not multiple of 4"
    return list(struct.unpack(f"<{len(raw) // 4}I", raw)), ""


def decode_own(binpath, uvt, ids, work, skip_special=False):
    inp = os.path.join(work, "dec.in")
    outp = os.path.join(work, "dec.out")
    with open(inp, "wb") as f:
        f.write(struct.pack(f"<{len(ids)}I", *ids))
    cmd = [binpath, uvt, "decode", inp, outp]
    if skip_special:
        cmd.append("--skip-special")
    r = run(cmd)
    if r.returncode != 0:
        return None, r.stderr.decode("utf-8", "replace")
    return open(outp, "rb").read(), ""


def bytes_to_unicode():
    bs = (list(range(ord("!"), ord("~") + 1)) +
          list(range(ord("¡"), ord("¬") + 1)) +
          list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def main():
    a = parse_args()
    tokjson = Tokenizer.from_file(a.json)

    # ---- 1. packer determinism + header counts
    with tempfile.TemporaryDirectory() as td:
        u1 = os.path.join(td, "a.uvt")
        u2 = os.path.join(td, "b.uvt")
        mk = os.path.join(ROOT, "tools", "make_tok.py")
        r1 = run([sys.executable, mk, "--json", a.json, "--out", u1])
        r2 = run([sys.executable, mk, "--json", a.json, "--out", u2])
        ok = r1.returncode == 0 and r2.returncode == 0
        detail = ""
        if ok:
            b1, b2 = open(u1, "rb").read(), open(u2, "rb").read()
            ref = open(a.uvt, "rb").read() if os.path.exists(a.uvt) else b""
            ok = b1 == b2 == ref
            magic = b1[:4] == b"UVT1"
            hdr = struct.unpack("<4sIIIIII", b1[:28]) if len(b1) >= 28 else ()
            ok = ok and magic and hdr[1] == 1 and hdr[2] == 128827 and hdr[3] == 4279 \
                 and hdr[4] == 124292 and hdr[5] == 262144
            detail = f"header={hdr} size={len(b1)}" if hdr else "short file"
        else:
            detail = (r1.stderr or r2.stderr).decode("utf-8", "replace")[:200]
        check("packer deterministic + UVT1 counts", ok, detail)

    # ---- 2. golden encode cases
    fixed = [
        " SVG:",
        "hello world",
        "12345 678",
        "a  b\n\nc",
        "你好世界",
        "こんにちは カタカナ",
        "<svg width=\"10\"></svg>",
        "<image>",
        "Hello<image>world",
        "<|User|>hello",
        "<|Assistant|>x<|User|>y",
        "</svg>",
        "</path><path d=\"M0 0\"/>",
        "<image><image>",
        ".99 .9999 0.99",
        "line1\nline2\r\nline3",
        "   ",
        "\t\n hi",
        "a   b",
        "a \r\n b",
        "  \n  ",
        "foo\nbar\n\nbaz",
        "a!b?c !!!hello hello!!!",
        "def f(x):\n    return x < 1\n",
        "a\x00b",
        "\u00a0\u2003x\u2028\u2029",
        "e\u0301x",
        "😀😀 hi",
        "١٢٣٤٥٦",
        "<td></td><tr></tr>",
        "<|ref|><|/ref|><|det|><|/det|>",
        "<|grounding|>",
        "  <g id=\"a\">\n    <path fill=\"#fff\"/>\n  </g>\n",
        "&#x1F600; &amp; <![CDATA[x]]>",
        "",
    ]
    # A deterministic mixed fuzz corpus (plus random fragments of real added tokens).
    rng = random.Random(20261221)
    atoms = [
        "a", "Z", "7", " ", "\t", "\n", "\r", "!", "?", "<", ">", "=", "/", "\"",
        ".", "-", "你", "好", "あ", "ア", "😀", "\u00a0", "\u2003", "\u200a",
        "<image>", "</svg>", "<svg", "</path>", ".99", "<|User|>", "<|Assistant|>",
        "<td>", "<tr>", "123", "4567", "foo", "bar", "Ġ", "é", "\x00",
    ]
    fuzz = ["".join(rng.choice(atoms) for _ in range(rng.randint(0, 14)))
            for _ in range(80)]

    with tempfile.TemporaryDirectory() as td:
        ok_fixed = True
        ok_fuzz = True
        first_bad = ""
        for i, s in enumerate(fixed + fuzz):
            exp = tokjson.encode(s, add_special_tokens=False).ids
            got, err = encode_own(a.bin, a.uvt, s, td)
            if got != exp:
                if i < len(fixed):
                    ok_fixed = False
                else:
                    ok_fuzz = False
                if not first_bad:
                    first_bad = f"case {i} {s!r}: got={got} exp={exp} err={err}"
        check("golden encode (fixed cases)", ok_fixed, "" if ok_fixed else first_bad)
        check("fuzz encode (80 cases)", ok_fuzz, "" if ok_fuzz else first_bad)

    # ---- 3. real SVG corpus encode
    corpus = []
    for rel in ("output/e2e-circles/output.svg", "output/e2e-circles/output.txt"):
        p = os.path.join(ROOT, rel)
        if os.path.exists(p):
            corpus.append((rel, open(p, encoding="utf-8").read()))
    with tempfile.TemporaryDirectory() as td:
        ok = bool(corpus)
        detail = ""
        for rel, text in corpus:
            exp = tokjson.encode(text, add_special_tokens=False).ids
            got, err = encode_own(a.bin, a.uvt, text, td)
            if got != exp:
                ok = False
                detail = f"{rel}: got {len(got or [])} ids exp {len(exp)} ids {err}"
                break
        check("real SVG corpus encode", ok, detail if detail else f"{len(corpus)} files")

    # ---- 4. decode parity for every encoded sample (skip false/true)
    rng = random.Random(7)
    with tempfile.TemporaryDirectory() as td:
        ok = True
        detail = ""
        sample_ids = [tokjson.encode(s, add_special_tokens=False).ids for s in fixed]
        # add random sequences of valid token ids (from real vocab, no encoding)
        all_ids = list(range(0, 200)) + [125430, 128799, 128800, 128815, 128825, 128826]
        for _ in range(20):
            sample_ids.append([rng.choice(all_ids) for _ in range(rng.randint(1, 16))])
        for ids in sample_ids:
            for skip in (False, True):
                exp = tokjson.decode(ids, skip_special_tokens=skip).encode("utf-8")
                got, err = decode_own(a.bin, a.uvt, ids, td, skip_special=skip)
                if got != exp:
                    ok = False
                    detail = f"ids={ids[:12]} skip={skip} got={got!r} exp={exp!r} err={err}"
                    break
            if not ok:
                break
        check("decode parity (skip_special both ways)", ok, detail)

    # ---- 4b. lossy UTF-8 decode of arbitrary raw byte tokens
    d = json.load(open(a.json, encoding="utf-8"))
    vocab = d["model"]["vocab"]
    b2u = bytes_to_unicode()
    bid = [vocab[b2u[b]] for b in range(256)]
    bad_seqs = [
        [0x80], [0xBF], [0xC0, 0x80], [0xC2], [0xE2, 0x82],
        [0xE2, 0x82, 0x41], [0xE0, 0x80, 0x80], [0xED, 0xA0, 0x80],
        [0xF0, 0x9F, 0x98], [0xF0, 0x82, 0x82, 0xAC], [0xF4, 0x90, 0x80, 0x80],
        [0xFF], [0xC3, 0xA9, 0x80, 0xE2, 0x82, 0xAC], [0xF0, 0x9F, 0x98, 0x80],
    ]
    with tempfile.TemporaryDirectory() as td:
        ok = True
        detail = ""
        for raw in bad_seqs:
            ids = [bid[b] for b in raw]
            for skip in (False, True):
                exp = tokjson.decode(ids, skip_special_tokens=skip).encode("utf-8")
                got, err = decode_own(a.bin, a.uvt, ids, td, skip_special=skip)
                if got != exp:
                    ok = False
                    detail = f"bytes={bytes(raw)!r} got={got!r} exp={exp!r} {err}"
                    break
            if not ok:
                break
        check("lossy UTF-8 decode (invalid byte tokens)", ok, detail)

    # ---- 5. real generated tokens -> own decode = HF decode
    tp = os.path.join(ROOT, "output/e2e-circles/tokens.bin")
    op = os.path.join(ROOT, "output/e2e-circles/output.txt")
    sp = os.path.join(ROOT, "output/e2e-circles/output.svg")
    with tempfile.TemporaryDirectory() as td:
        raw = open(tp, "rb").read()
        ids = list(struct.unpack(f"<{len(raw) // 4}I", raw))
        got_n, err1 = decode_own(a.bin, a.uvt, ids, td, skip_special=False)
        got_s, err2 = decode_own(a.bin, a.uvt, ids, td, skip_special=True)
        exp_n = tokjson.decode(ids, skip_special_tokens=False).encode("utf-8")
        exp_s = tokjson.decode(ids, skip_special_tokens=True).encode("utf-8")
        ok = got_n == exp_n == open(op, "rb").read() and got_s == exp_s
        check("real generated tokens decode", ok, f"{len(ids)} ids, {len(got_n or b'')} bytes {err1}{err2}")

    # ---- 6. prompt assembly with own tokenizer (all-token + vector contracts)
    mp = os.path.join(ROOT, "tools", "make_prompt.py")
    with tempfile.TemporaryDirectory() as td:
        p1057 = os.path.join(td, "p1057.bin")
        r = run([sys.executable, mp, "--tok", a.uvt, "--image-slots", "1057",
                 "--suffix", " SVG:", "--out", p1057])
        ok = r.returncode == 0
        detail = r.stderr.decode("utf-8", "replace")[:160]
        if ok:
            b = open(p1057, "rb").read()
            n = struct.unpack("<I", b[:4])[0]
            kinds = []
            vals = []
            off = 4
            for _ in range(n):
                k, v = struct.unpack("<II", b[off:off + 8])
                kinds.append(k)
                vals.append(v)
                off += 8
            exp_vals = [0] + [128815] * 1057 + [125430, 28]
            ok = (n == 1060 and off == len(b) and kinds == [0] * 1060 and vals == exp_vals)
            detail = f"n_pos={n} vals_head={vals[:3]} vals_tail={vals[-3:]}"
        check("prompt assembly [bos]+1057*<image>+tok(' SVG:')", ok, detail)

        np.save(os.path.join(td, "v.npy"), np.arange(2 * 1280, dtype="<f4").reshape(2, 1280))
        pv = os.path.join(td, "pv.bin")
        r = run([sys.executable, mp, "--tok", a.uvt, "--vectors", os.path.join(td, "v.npy"),
                 "--suffix", " SVG:", "--out", pv])
        ok = r.returncode == 0
        detail = r.stderr.decode("utf-8", "replace")[:160]
        if ok:
            b = open(pv, "rb").read()
            n = struct.unpack("<I", b[:4])[0]
            ok = n == 5 and len(b) == 4 + 8 + 2 * (4 + 1280 * 4) + 2 * 8
            off = 4
            kinds = []
            toks = []
            for i in range(n):
                k = struct.unpack("<I", b[off:off + 4])[0]
                kinds.append(k)
                off += 4
                if k == 0:
                    toks.append(struct.unpack("<I", b[off:off + 4])[0]); off += 4
                else:
                    off += 1280 * 4
            ok = ok and kinds == [0, 1, 1, 0, 0] and toks == [0, 125430, 28]
            detail = f"n={n} kinds={kinds} toks={toks}"
        check("prompt assembly vector contract", ok, detail)

    # ---- 7. detok wrapper uses bin/tokenizer, no HF import
    detok = os.path.join(ROOT, "tools", "detok.py")
    with tempfile.TemporaryDirectory() as td:
        o1 = os.path.join(td, "d1.txt")
        o2 = os.path.join(td, "d2.txt")
        r1 = run([sys.executable, detok, "--tok", a.uvt, "--skip-special",
                  "--out", o2, tp])
        r2 = run([sys.executable, detok, "--tok", a.uvt, "--out", o1, tp])
        ok = r1.returncode == 0 and r2.returncode == 0
        if ok:
            ok = open(o1, "rb").read() == open(op, "rb").read() and \
                 open(o2, "rb").read() == open(sp, "rb").read()
        check("tools/detok.py via own tokenizer", ok,
              (r1.stderr or r2.stderr).decode("utf-8", "replace")[:160])
        srcs = open(mp).read() + open(detok).read()
        check("make_prompt.py/detok.py do not import tokenizers",
              "tokenizers" not in srcs.replace("tokenizer", ""))

    # ---- 8. SVG extraction + XML validity
    sx = os.path.join(ROOT, "tools", "svg_extract.py")
    with tempfile.TemporaryDirectory() as td:
        outsvg = os.path.join(td, "out.svg")
        r = run([sys.executable, sx, "--in", op, "--out", outsvg])
        ok = r.returncode == 0 and os.path.exists(outsvg) and \
             open(outsvg, "rb").read() == open(sp, "rb").read()
        bad = os.path.join(td, "bad.txt")
        open(bad, "w").write("no svg here")
        rb = run([sys.executable, sx, "--in", bad, "--out", os.path.join(td, "b.svg")])
        check("SVG extraction + XML well-formedness", ok and rb.returncode != 0,
              r.stderr.decode("utf-8", "replace")[:160])

    # ---- 9. binary hygiene: statically linked ELF, no PT_INTERP/PT_DYNAMIC
    binf = open(a.bin, "rb").read() if os.path.exists(a.bin) else b""
    ok = len(binf) > 64 and binf[:4] == b"\x7fELF"
    interp = dynamic = False
    if ok:
        if binf[4] != 2 or binf[5] != 1:
            ok = False
        phoff = struct.unpack_from("<Q", binf, 32)[0]
        phentsize, phnum = struct.unpack_from("<HH", binf, 54)
        for i in range(phnum):
            p_type = struct.unpack_from("<I", binf, phoff + i * phentsize)[0]
            interp |= p_type == 3
            dynamic |= p_type == 2
        ok = ok and not interp and not dynamic
    check("bin/tokenizer static ELF (no PT_INTERP/PT_DYNAMIC)", ok, f"size={len(binf)}")

    nfail = sum(1 for _, p, _ in results if not p)
    print(f"\n{len(results) - nfail}/{len(results)} PASS")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
