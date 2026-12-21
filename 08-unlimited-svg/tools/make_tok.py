#!/usr/bin/env python3
"""Pack a HuggingFace tokenizer.json into the UVT1 binary format (stdlib only).

Usage: python3 tools/make_tok.py --json tokenizer.json --out tokenizer.uvt

Layout is documented in docs/tokenizer-spec.md.  The produced file is consumed
by the freestanding NASM binary bin/tokenizer.
"""
import argparse
import json
import struct
import unicodedata

HEADER_SIZE = 80
MAGIC = b"UVT1"
VERSION = 1

# Unicode White_Space property (what regex \s matches in Unicode mode).
WHITESPACE = {
    0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0x85, 0xA0, 0x1680,
    0x2028, 0x2029, 0x202F, 0x205F, 0x3000,
} | set(range(0x2000, 0x200B))


def bytes_to_unicode():
    """GPT-2 reversible byte -> unicode char table used by ByteLevel BPE."""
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


def build_class_table():
    """u8[0x110000]: 1=L 2=M 4=P 8=S 16=N 32=space."""
    cat_bit = {"L": 1, "M": 2, "P": 4, "S": 8, "N": 16}
    out = bytearray(0x110000)
    for cp in range(0x110000):
        v = cat_bit.get(unicodedata.category(chr(cp))[0], 0)
        if cp in WHITESPACE:
            v |= 32
        out[cp] = v
    return bytes(out)


def align8(buf):
    while len(buf) % 8:
        buf.append(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="/content/weights/tokenizer.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    d = json.load(open(a.json, encoding="utf-8"))
    vocab = d["model"]["vocab"]              # unicode byte-level token -> id
    added = d["added_tokens"]
    merges_raw = d["model"]["merges"]

    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    # ---- unified raw-byte token table (base vocab + extra added ids)
    max_id = max(max(vocab.values()), max(t["id"] for t in added))
    n_tokens = max_id + 1
    tok_bytes = [None] * n_tokens
    def token_to_raw(s):
        # GPT-2 byte-level chars map back to single bytes; any literal char
        # outside that alphabet (e.g. the special-token wrappers) passes
        # through as its UTF-8 bytes, matching the HF ByteLevel decoder.
        out = bytearray()
        for ch in s:
            if ch in u2b:
                out.append(u2b[ch])
            else:
                out.extend(ch.encode("utf-8"))
        return bytes(out)

    for s, i in vocab.items():
        tok_bytes[i] = token_to_raw(s)
    for t in added:
        raw = t["content"].encode("utf-8")
        i = t["id"]
        if tok_bytes[i] is None:
            tok_bytes[i] = raw
        elif tok_bytes[i] != raw:
            raise SystemExit(f"added token {i} disagrees with vocab bytes")
    if any(x is None for x in tok_bytes):
        raise SystemExit("internal: sparse token id in vocab/added tables")

    # ---- 256 byte -> single-byte token id
    byte_ids = []
    for b in range(256):
        ch = b2u[b]
        if ch not in vocab:
            raise SystemExit(f"missing single-byte token for byte {b}")
        byte_ids.append(vocab[ch])

    # ---- tflags: bit0 = special (from added_tokens)
    tflags = bytearray(n_tokens)
    for t in added:
        if t["special"]:
            tflags[t["id"]] |= 1

    # ---- merge rank list: (a_id, b_id, merged_id) and hash table
    merges = []
    for m in merges_raw:
        if isinstance(m, str):
            x, y = m.split(" ")
        else:
            x, y = m
        try:
            ai, bi, mi = vocab[x], vocab[y], vocab[x + y]
        except KeyError as e:
            raise SystemExit(f"bad merge {m!r}: {e}")
        merges.append((ai, bi, mi))
    n_merges = len(merges)

    n_buckets = 1
    while n_buckets < 2 * n_merges:
        n_buckets <<= 1
    hash_shift = 64 - (n_buckets.bit_length() - 1)
    buckets = [None] * n_buckets
    mask = n_buckets - 1
    for rank, (ai, bi, mi) in enumerate(merges):
        key = (ai << 32) | bi
        idx = ((key * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF) >> hash_shift
        while buckets[idx] is not None:
            idx = (idx + 1) & mask
        buckets[idx] = (key, rank, mi)

    # ---- added tokens sorted by (first byte, length descending) + 257 index
    added_entries = [(t["content"].encode("utf-8"), t["id"], 1 if t["special"] else 0)
                     for t in added]
    added_entries.sort(key=lambda e: (e[0][0], -len(e[0])))
    added_blob = bytearray()
    added_rows = []
    counts = [0] * 256
    for raw, tid, sp in added_entries:
        counts[raw[0]] += 1
        added_rows.append((tid, len(added_blob), len(raw), sp))
        added_blob += raw
    added_idx = [0]
    for c in counts:
        added_idx.append(added_idx[-1] + c)
    assert added_idx[-1] == len(added_rows)

    # ---- token offset table + blob
    tok_off = [0]
    tok_blob = bytearray()
    for b in tok_bytes:
        tok_blob += b
        tok_off.append(len(tok_blob))

    # ---- sections, 8-byte aligned
    buf = bytearray(HEADER_SIZE)

    def add_section(data, pack_fmt=None):
        align8(buf)
        off = len(buf)
        if pack_fmt:
            for item in data:
                if isinstance(item, (tuple, list)):
                    buf.extend(struct.pack(pack_fmt, *item))
                else:
                    buf.extend(struct.pack(pack_fmt, item))
        else:
            buf.extend(data)
        return off

    off_tok_off = add_section(tok_off, "<I")
    off_tok_blob = add_section(tok_blob)
    off_added = add_section(added_rows, "<4I")
    off_added_idx = add_section(added_idx, "<I")
    off_merges = add_section(merges, "<3I")
    off_hash = add_section([(0, 0xFFFFFFFF, 0) if b is None else b for b in buckets], "<Q2I")
    off_tflags = add_section(tflags)
    off_byte_ids = add_section(byte_ids, "<I")
    off_cls = add_section(build_class_table())
    off_added_blob = add_section(added_blob)
    align8(buf)
    total_size = len(buf)

    header = struct.pack(
        "<4s19I", MAGIC, VERSION, n_tokens, len(added_rows), n_merges,
        n_buckets, hash_shift, off_tok_off, off_tok_blob, off_added,
        off_added_idx, off_merges, off_hash, off_tflags, off_byte_ids,
        off_cls, off_added_blob, total_size, 0, 0)
    assert len(header) == HEADER_SIZE
    buf[:HEADER_SIZE] = header

    with open(a.out, "wb") as f:
        f.write(buf)
    print(f"wrote {a.out}: {total_size} bytes, {n_tokens} tokens, "
          f"{len(added_rows)} added, {n_merges} merges, {n_buckets} buckets")


if __name__ == "__main__":
    main()
