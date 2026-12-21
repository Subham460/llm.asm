#!/usr/bin/env python3
"""M5 tests: sampler, no-repeat-ngram, streaming text and direct SVG output.

Uses the tiny synthetic decoder (`build/tiny.uvs`) so milli/microsecond-scale
generation lets us check exact token ids, determinism, EOS/cap behaviour and
the raw syscall streaming paths without the real 3 GB weights.
"""
import argparse
import os
import struct
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPT_IDS = [241, 160, 175, 229]   # tokens-L4: first 5 greedy ids are distinct
EOS_PROMPT_IDS = [11, 10]       # greedy next token is id 1 (EOS) on tiny.uvs
MAX_NEW = 20

results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    return bool(cond)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "bin", "decoder"))
    ap.add_argument("--uvs", default=os.path.join(ROOT, "build", "tiny.uvs"))
    return ap.parse_args()


def write_prompt(path, items):
    """items: list of token ids or ('vec', raw f32 bytes)."""
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(items)))
        for it in items:
            if isinstance(it, int):
                f.write(struct.pack("<II", 0, it))
            else:
                kind, raw = it
                assert kind == "vec"
                f.write(struct.pack("<I", 1))
                f.write(raw)


def run_ids(binpath, uvs, prompt, args, work, outname="tokens.bin"):
    out = os.path.join(work, outname)
    r = subprocess.run([binpath, uvs, prompt, out] + [str(a) for a in args],
                       capture_output=True)
    ids = None
    if r.returncode == 0 and os.path.exists(out):
        raw = open(out, "rb").read()
        if len(raw) % 4 == 0:
            ids = list(struct.unpack(f"<{len(raw) // 4}I", raw))
    return r, ids


def make_uvt(path, table, specials=()):
    """Minimal UVT1 file (token offsets, blob, flags) for detokenize tests."""
    n = max(max(table), max(specials, default=0)) + 1
    offsets = [0]
    blob = bytearray()
    for i in range(n):
        blob.extend(table.get(i, b""))
        offsets.append(len(blob))
    flags = bytearray(n)
    for s in specials:
        flags[s] = 1

    buf = bytearray(80)

    def add_section(data):
        while len(buf) % 8:
            buf.append(0)
        off = len(buf)
        buf.extend(data)
        return off

    off_off = add_section(b"".join(struct.pack("<I", x) for x in offsets))
    off_blob = add_section(bytes(blob))
    off_flags = add_section(bytes(flags))
    hdr = struct.pack(
        "<4s19I", b"UVT1", 1, n, 0, 0, 0, 0,
        off_off, off_blob, 0, 0, 0, 0, off_flags, 0, 0, 0, len(buf), 0, 0,
    )
    buf[:80] = hdr
    with open(path, "wb") as f:
        f.write(buf)


def lossy(raw):
    return raw.decode("utf-8", "replace").encode("utf-8")


def elf_has_static_only(path):
    data = open(path, "rb").read()
    if data[:4] != b"\x7fELF" or data[4] != 2:
        return False
    phoff = struct.unpack_from("<Q", data, 32)[0]
    phentsize = struct.unpack_from("<H", data, 54)[0]
    phnum = struct.unpack_from("<H", data, 56)[0]
    for i in range(phnum):
        off = phoff + i * phentsize
        if off + 4 > len(data):
            return False
        p_type = struct.unpack_from("<I", data, off)[0]
        if p_type in (2, 3):       # PT_DYNAMIC, PT_INTERP
            return False
    return True


def main():
    a = parse_args()
    work = tempfile.mkdtemp(prefix="m5test-")
    prompt = os.path.join(work, "prompt.bin")
    write_prompt(prompt, PROMPT_IDS)

    def gen(args, p=prompt, tag="tokens.bin"):
        return run_ids(a.bin, a.uvs, p, args, work, tag)

    # ---- 1. greedy default and aliases -------------------------------
    r_pos, g_pos = gen([MAX_NEW], tag="greedy_pos.bin")
    r_flag, g_flag = gen(["--max-new", MAX_NEW], tag="greedy_flag.bin")
    variants = {
        "temp0": [MAX_NEW, "--temperature", "0"],
        "temp0.0": [MAX_NEW, "--temp", "0.0"],
        "greedy": [MAX_NEW, "--greedy"],
        "temp-then-greedy": [MAX_NEW, "--temperature", "0.7", "--greedy"],
        "topp-then-greedy": [MAX_NEW, "--top-p", "0.9", "--greedy"],
    }
    ok = r_pos.returncode == 0 and g_pos is not None and len(g_pos) == MAX_NEW
    ok = ok and r_flag.returncode == 0 and g_flag == g_pos
    bad = ""
    for name, args in variants.items():
        rr, gg = gen(args, tag=f"greedy_{name}.bin")
        if rr.returncode != 0 or gg != g_pos:
            ok = False
            bad = f"{name}: rc={rr.returncode} ids={gg}"
            break
    check("greedy default + CLI aliases identical", ok, bad or f"{len(g_pos or [])} ids")

    # ---- 2. EOS and token cap ----------------------------------------
    eos_prompt = os.path.join(work, "eos.prompt")
    write_prompt(eos_prompt, EOS_PROMPT_IDS)
    r_eos, ids_eos = gen([MAX_NEW], p=eos_prompt, tag="eos.bin")
    ok_eos = r_eos.returncode == 0 and ids_eos == [1]
    r_cap, ids_cap = gen([5], tag="cap5.bin")
    r_cap_flag, ids_cap_flag = gen(["--max-new", "5"], tag="cap5f.bin")
    ok_cap = (r_cap.returncode == 0 and r_cap_flag.returncode == 0
              and ids_cap == ids_cap_flag == g_pos[:5])
    check("stops on EOS id 1 / respects token cap", ok_eos and ok_cap,
          f"eos={ids_eos} cap_len={len(ids_cap or [])}")

    # ---- 3. temperature sampling: determinism and sharp limit --------
    r_t1, t1 = gen([MAX_NEW, "--temperature", "0.8", "--seed", "12345"], tag="t1.bin")
    r_t2, t2 = gen([MAX_NEW, "--temperature", "0.8", "--seed", "12345"], tag="t2.bin")
    r_t3, t3 = gen([MAX_NEW, "--temperature", "0.8", "--seed", "12346"], tag="t3.bin")
    r_s0a, s0a = gen([MAX_NEW, "--temperature", "1", "--seed", "0"], tag="s0a.bin")
    r_s0b, s0b = gen([MAX_NEW, "--temperature", "1", "--seed", "0"], tag="s0b.bin")
    r_sharp, sharp = gen([MAX_NEW, "--temperature", "1e-6"], tag="sharp.bin")
    ok_temp = (
        r_t1.returncode == 0 and t1 == t2 and len(t1) == MAX_NEW
        and r_t3.returncode == 0 and t3 != t1
        and t1 != g_pos
        and r_s0a.returncode == 0 and s0a == s0b and len(s0a) == MAX_NEW
        and r_sharp.returncode == 0 and sharp == g_pos
    )
    check("temperature sampling deterministic per seed / sharp = greedy", ok_temp,
          f"seed12345[:4]={t1[:4] if t1 else None} seed12346[:4]={t3[:4] if t3 else None}")

    # ---- 4. top-p nucleus semantics ----------------------------------
    r_p1, p1 = gen([MAX_NEW, "--top-p", "0.000001", "--seed", "1"], tag="p1.bin")
    r_p2, p2 = gen([MAX_NEW, "--top-p", "0.000001", "--temperature", "0.7",
                    "--seed", "1"], tag="p2.bin")
    r_full, full = gen([MAX_NEW, "--temperature", "0.8", "--seed", "7"], tag="full.bin")
    r_full1, full1 = gen([MAX_NEW, "--temperature", "0.8", "--top-p", "1.0",
                          "--seed", "7"], tag="full1.bin")
    r_full2, full2 = gen([MAX_NEW, "--temperature", "0.8", "--top-p", "2.0",
                          "--seed", "7"], tag="full2.bin")
    r_imp, imp = gen([MAX_NEW, "--top-p", "0.9", "--seed", "1"], tag="imp.bin")
    r_exp, exp = gen([MAX_NEW, "--temperature", "1", "--top-p", "0.9",
                      "--seed", "1"], tag="exp.bin")
    ok_topp = (
        r_p1.returncode == 0 and p1 == g_pos
        and r_p2.returncode == 0 and p2 == g_pos
        and r_full.returncode == 0 and full1 == full and full2 == full
        and r_imp.returncode == 0 and imp == exp and len(imp) == MAX_NEW
        and imp != g_pos
    )
    check("top-p nucleus (tiny p = greedy, p>=1 = full, implies T=1)", ok_topp,
          f"top-p0.9[:4]={imp[:4] if imp else None}")

    # ---- 5. no-repeat-ngram ------------------------------------------
    r_ng2, ng2 = gen([60, "--no-repeat-ngram", "2"], tag="ng2.bin")
    r_ng3, ng3 = gen([100, "--no-repeat-ngram", "3"], tag="ng3.bin")
    r_ng1, ng1 = gen([30, "--no-repeat-ngram", "1"], tag="ng1.bin")
    r_base, base = gen([100], tag="base100.bin")

    def all_unique(seq, n):
        grams = [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]
        return len(grams) == len(set(grams))

    ok_ng = (r_ng2.returncode == 0 and len(ng2) == 60 and
             all_unique(PROMPT_IDS + ng2, 2) and ng2 != g_pos[:60])
    ok_ng = ok_ng and (r_ng3.returncode == 0 and len(ng3) == 100 and
                       all_unique(PROMPT_IDS + ng3, 3) and ng3 != base)
    ok_ng = ok_ng and (r_ng1.returncode == 0 and len(ng1) == 30 and
                       all_unique(PROMPT_IDS + ng1, 1))
    # temperature + ngram stays deterministic and non-repeating
    r_ngt, ngt = gen([60, "--temperature", "0.8", "--no-repeat-ngram", "2",
                      "--seed", "42"], tag="ngt.bin")
    ok_ng = ok_ng and (r_ngt.returncode == 0 and len(ngt) == 60 and
                       all_unique(PROMPT_IDS + ngt, 2))
    check("no-repeat-ngram size 1/2/3 + sampling", ok_ng,
          f"ng2!=greedy at {next((i for i,(x,y) in enumerate(zip(g_pos, ng2)) if x != y), -1)}")

    # ngram size 1 over a prompt containing every vocab id => all banned fallback
    alltok_prompt = os.path.join(work, "alltokens.prompt")
    all_ids = list(range(256))
    write_prompt(alltok_prompt, all_ids)
    r_all, ids_all = gen([5, "--no-repeat-ngram", "1"], p=alltok_prompt, tag="allban.bin")
    check("all-banned ngram fallback still samples", r_all.returncode == 0 and
          ids_all is not None and len(ids_all) == 5)

    # repeated vector placeholders (id 128815 > tiny vocab) must not index OOB
    cfg = open(a.uvs + ".cfg").read().splitlines()
    hidden = next(int(line.split("=")[1]) for line in cfg if line.startswith("hidden="))
    vec_prompt = os.path.join(work, "vec.prompt")
    zero_vec = ("vec", bytes(hidden * 4))
    write_prompt(vec_prompt, [zero_vec, zero_vec, zero_vec])
    r_vec, ids_vec = gen([5, "--no-repeat-ngram", "2"], p=vec_prompt, tag="vecng.bin")
    check("ngram history handles vector prompt slots safely",
          r_vec.returncode == 0 and ids_vec is not None and len(ids_vec) == 5)

    # ---- 6. streaming UTF-8 / skip-special ---------------------------
    r5, ids5 = gen([5], tag="ids5.bin")
    ok_ids5 = r5.returncode == 0 and ids5 is not None and len(set(ids5)) == 5
    if ok_ids5:
        uvt_utf8 = os.path.join(work, "utf8.uvt")
        # Deliberately split valid 3-byte and 4-byte chars across token
        # boundaries, then include a special token, a surrogate sequence,
        # invalid bytes and a truncated tail.
        table = {
            ids5[0]: b"\xe4\xbd",
            ids5[1]: b"\xa0<|S|>",
            ids5[2]: b"\xf0\x9f",
            ids5[3]: b"\x98\x80\xed\xa0\x80\xff",
            ids5[4]: b"\xc3",
        }
        specials = {ids5[1]}
        make_uvt(uvt_utf8, table, specials)
        ok_stream = True
        detail = ""
        for skip in (False, True):
            txt = os.path.join(work, f"utf8_{int(skip)}.txt")
            tok = os.path.join(work, f"utf8_{int(skip)}.ids")
            cmd = [a.bin, a.uvs, prompt, tok, "5", "--tok", uvt_utf8, "--text", txt]
            if skip:
                cmd.append("--skip-special")
            rr = subprocess.run(cmd, capture_output=True)
            raw = b"".join(table[i] for i in ids5 if not (skip and i in specials))
            expected = lossy(raw)
            got = open(txt, "rb").read() if os.path.exists(txt) else None
            if rr.returncode != 0 or got != expected:
                ok_stream = False
                detail = f"skip={skip} rc={rr.returncode} got={got!r} exp={expected!r}"
                break
        # Also cross-check against the real UVT1 tokenizer when available.
        real_tok = os.path.join(ROOT, "build", "tokenizer.uvt")
        tok_bin = os.path.join(ROOT, "bin", "tokenizer")
        if ok_stream and os.path.exists(real_tok) and os.path.exists(tok_bin):
            r30, ids30 = gen([30], tag="real_ids30.bin")
            if r30.returncode == 0 and ids30 is not None:
                txt = os.path.join(work, "real_stream.txt")
                tok = os.path.join(work, "real_stream.ids")
                rr = subprocess.run(
                    [a.bin, a.uvs, prompt, tok, "30", "--tok", real_tok,
                     "--text", txt, "--skip-special"], capture_output=True)
                ref = os.path.join(work, "real_decode.txt")
                rb = subprocess.run(
                    [tok_bin, real_tok, "decode", tok, ref, "--skip-special"],
                    capture_output=True)
                got = open(txt, "rb").read() if os.path.exists(txt) else None
                exp = open(ref, "rb").read() if os.path.exists(ref) else None
                if rr.returncode != 0 or rb.returncode != 0 or got != exp:
                    ok_stream = False
                    detail = (f"real tokenizer mismatch rc={rr.returncode}/"
                              f"{rb.returncode} got={got!r} exp={exp!r}")
        check("streaming lossy UTF-8 across token boundaries + skip-special",
              ok_stream, detail)
    else:
        check("streaming lossy UTF-8 across token boundaries + skip-special", False,
              "could not get 5 distinct generated ids")

    # ---- 7. direct SVG streaming -------------------------------------
    if ok_ids5:
        uvt_svg = os.path.join(work, "svg.uvt")
        pieces = [b"xx<sv", b'g a="1">', b"<rect/>", b"</sv", b"g>yy"]
        make_uvt(uvt_svg, {ids5[i]: pieces[i] for i in range(5)})
        expected_text = b"".join(pieces)
        expected_svg = b'<svg a="1"><rect/></svg>'
        texts = [
            ("both", ["--text", os.path.join(work, "svg_both.txt"),
                      "--svg", os.path.join(work, "svg_both.svg")]),
            ("text", ["--text", os.path.join(work, "svg_only.txt")]),
            ("svg", ["--svg", os.path.join(work, "svg_only.svg")]),
        ]
        ok_svg = True
        detail = ""
        for name, opts in texts:
            tok = os.path.join(work, f"svg_{name}.ids")
            cmd = [a.bin, a.uvs, prompt, tok, "5", "--tok", uvt_svg] + opts
            rr = subprocess.run(cmd, capture_output=True)
            if rr.returncode != 0:
                ok_svg = False
                detail = f"{name}: rc={rr.returncode} err={rr.stderr!r}"
                break
            if "--text" in opts:
                p = opts[opts.index("--text") + 1]
                if open(p, "rb").read() != expected_text:
                    ok_svg = False
                    detail = f"{name}: text mismatch {open(p, 'rb').read()!r}"
                    break
            if "--svg" in opts:
                p = opts[opts.index("--svg") + 1]
                if open(p, "rb").read() != expected_svg:
                    ok_svg = False
                    detail = f"{name}: svg mismatch {open(p, 'rb').read()!r}"
                    break
        check("direct SVG extraction/streaming with --text/--svg", ok_svg,
              detail or f"svg={expected_svg!r}")

        # --text/--svg require --tok and generation mode
        bad1 = subprocess.run([a.bin, a.uvs, prompt, os.path.join(work, "x.ids"),
                               "5", "--text", os.path.join(work, "x.txt")],
                              capture_output=True)
        bad2 = subprocess.run([a.bin, a.uvs, prompt, os.path.join(work, "x.ids"),
                               "--tok", uvt_svg, "--svg", os.path.join(work, "x.svg")],
                              capture_output=True)
        check("--text/--svg validate --tok and generation mode",
              bad1.returncode != 0 and bad2.returncode != 0)

    # ---- 8. static ELF hygiene ---------------------------------------
    check("bin/decoder static ELF (no PT_INTERP/PT_DYNAMIC)",
          elf_has_static_only(a.bin), f"size={os.path.getsize(a.bin)}")

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\n{passed}/{len(results)} PASS")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
