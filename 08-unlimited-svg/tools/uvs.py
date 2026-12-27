"""UVS1 weight container: writer, reader, and Q8_0 / Q4_0 quantization.

Layout (little-endian):

  file header (64 bytes)
    0   char[4]  magic "UVS1"
    4   u32      version = 1
    8   u32      n_tensors
   12   u32      table_off (= 64)
   16   u64      data_off
   24   u64      flags  (bit0: any tensor is quantized)
   32   u64      file_size
   40   u8[24]   reserved

  tensor table: n_tensors entries of 128 bytes
    0   char[72] name (NUL padded)
   72   u32      dtype   0=F32 1=F16 2=BF16 3=Q8_0 4=Q4_0
   76   u32      ndim
   80   u32[4]   dims
   96   u64      offset   (absolute file offset, 64B aligned)
  104   u64      nbytes
  112   u64[2]   reserved

  data: each tensor padded to a 64-byte boundary.

Quantized blocks (row-major, block along the last dim):
  Q8_0: 34 bytes = fp16 d, then 32 x int8.  w = d * q.   d = amax/127
  Q4_0: 18 bytes = fp16 d, then 16 bytes = 32 x 4-bit (low nibble = even idx,
        stored as (q + 8)), w = d * (nibble - 8).       d = amax/8 ... see quant_q4_0
"""
import json
import os
import struct

MAGIC = b"UVS1"
VERSION = 1
HDR = struct.Struct("<4sIIIQQQ24s")   # 64 bytes
ENT = struct.Struct("<72sII4IQQQQ")   # 128 bytes
ENTRY_SIZE = 128
TABLE_OFF = 64

F32, F16, BF16, Q8_0, Q4_0, Q4_0X = 0, 1, 2, 3, 4, 5
DTYPE_NAMES = {0: "f32", 1: "f16", 2: "bf16", 3: "q8_0", 4: "q4_0", 5: "q4_0x"}
Q8_BLK = 34
Q4_BLK = 18


def quant_q8_0(a):
    """a: float32 (..., K) with K % 32 == 0 -> uint8 bytes (..., K/32 * 34)."""
    import numpy as np
    a = np.ascontiguousarray(a, dtype=np.float32)
    k = a.shape[-1]
    assert k % 32 == 0, k
    rows = a.reshape(-1, k // 32, 32)
    amax = np.abs(rows).max(axis=2)
    d = (amax / 127.0).astype(np.float16)
    df = d.astype(np.float32)
    inv = np.zeros_like(df)
    np.divide(1.0, df, out=inv, where=df > 0)
    q = np.rint(rows * inv[..., None]).clip(-127, 127).astype(np.int8)
    nb = rows.shape[0] * rows.shape[1]
    out = np.empty((nb, Q8_BLK), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8).reshape(nb, 32)
    return out.reshape(*a.shape[:-1], k // 32, Q8_BLK).tobytes()


def dequant_q8_0(raw, shape):
    import numpy as np
    k = shape[-1]
    nb = int(np.prod(shape)) // 32
    blk = np.frombuffer(raw, dtype=np.uint8, count=nb * Q8_BLK).reshape(nb, Q8_BLK)
    d = blk[:, 0:2].copy().view(np.float16).astype(np.float32)      # (nb,1)
    q = blk[:, 2:].copy().view(np.int8).astype(np.float32)          # (nb,32)
    w = (q * d).reshape(shape)
    return w


def quant_q4_0(a):
    """Symmetric-ish Q4_0: d = amax/7, q in [-8,7] stored as q+8.
    (A plain 4-bit symmetric quant: dequant w = d*(q8-8), range +-8*d.)"""
    import numpy as np
    a = np.ascontiguousarray(a, dtype=np.float32)
    k = a.shape[-1]
    assert k % 32 == 0, k
    rows = a.reshape(-1, k // 32, 32)
    amax = np.abs(rows).max(axis=2)
    d = (amax / 7.0).astype(np.float16)
    df = d.astype(np.float32)
    inv = np.zeros_like(df)
    np.divide(1.0, df, out=inv, where=df > 0)
    q = np.rint(rows * inv[..., None]).clip(-8, 7).astype(np.int8) + 8
    lo = q[..., 0::2].astype(np.uint8)
    hi = q[..., 1::2].astype(np.uint8)
    packed = (lo | (hi << 4))                                     # (rows,16)
    nb = rows.shape[0] * rows.shape[1]
    out = np.empty((nb, Q4_BLK), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed.reshape(nb, 16)
    return out.reshape(*a.shape[:-1], k // 32, Q4_BLK).tobytes()


def dequant_q4_0(raw, shape):
    import numpy as np
    k = shape[-1]
    nb = int(np.prod(shape)) // 32
    blk = np.frombuffer(raw, dtype=np.uint8, count=nb * Q4_BLK).reshape(nb, Q4_BLK)
    d = blk[:, 0:2].copy().view(np.float16).astype(np.float32)
    p = blk[:, 2:]
    lo = (p & 0x0F).astype(np.int8).astype(np.float32) - 8.0
    hi = (p >> 4).astype(np.int8).astype(np.float32) - 8.0
    q = np.empty((nb, 32), dtype=np.float32)
    q[:, 0::2] = lo
    q[:, 1::2] = hi
    return (q * d).reshape(shape)



def quant_q4_0x(a):
    """Runtime-packed symmetric 4-bit (Q4_0X), block-128 with optional 64 tail.

    Layout per tensor (SoA): all packed nibble rows first, then all scale rows.
    Each row is K weights (K % 64 == 0): U = K // 128 full 128-weight units
    (64 nibble bytes + 2-byte fp16 scale each), plus an optional 64-weight tail
    (32 nibble bytes + 2-byte fp16 scale).  Nibbles are packed in four 32-weight
    subblocks of 16 bytes (low nibble = even index); one fp16 scale covers each
    128-weight unit.  Weight quant:
    d = fp16(0.88 * amax / 7.5), n = rint(w/d + 7.5) in 0..15,
    dequant w = d * (n - 7.5).  This is the layout consumed by uvs_gemv_q4_0x.
    """
    import numpy as np
    a = np.ascontiguousarray(a, dtype=np.float32)
    K = a.shape[-1]
    assert K % 64 == 0, K
    R = int(np.prod(a.shape[:-1])) if a.ndim > 1 else 1
    x = a.reshape(R, K)
    U = K // 128
    tail = (K % 128) // 64

    def qblock(mat, nblk):
        # mat: (n, nblk*32) -> packed nibbles (n, nblk*16), fp16 scale bytes (n, 2)
        amax = np.abs(mat).max(axis=1)
        d = (amax * (0.88 / 7.5)).astype(np.float16)
        df = d.astype(np.float32)
        inv = np.zeros_like(df)
        np.divide(1.0, df, out=inv, where=df > 0)
        q = np.rint(mat * inv[:, None] + 7.5).clip(0, 15).astype(np.uint8)
        q = q.reshape(-1, nblk, 32)
        p = q[:, :, 0::2] | (q[:, :, 1::2] << 4)      # (n, nblk, 16)
        return p.reshape(-1, nblk * 16), d.view(np.uint8).reshape(-1, 2)

    if U:
        nib, sc = qblock(x[:, :U * 128].reshape(R * U, 128), 4)
        nib = nib.reshape(R, U * 64)
        sc = sc.reshape(R, U * 2)
    else:
        nib = np.zeros((R, 0), dtype=np.uint8)
        sc = np.zeros((R, 0), dtype=np.uint8)
    if tail:
        tnib, tsc = qblock(x[:, U * 128:].reshape(R, 64), 2)
        tnib = tnib.reshape(R, 32)
        tsc = tsc.reshape(R, 2)
        nib = np.concatenate([nib, tnib], axis=1)
        sc = np.concatenate([sc, tsc], axis=1)
    return nib.tobytes() + sc.tobytes()


def dequant_q4_0x(raw, shape):
    import numpy as np
    K = shape[-1]
    R = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
    U = K // 128
    tail = (K % 128) // 64
    nib_stride = U * 64 + tail * 32
    sc_stride = U * 2 + tail * 2
    buf = np.frombuffer(raw, dtype=np.uint8)
    nib = buf[:R * nib_stride].reshape(R, nib_stride)
    sc = buf[R * nib_stride:R * nib_stride + R * sc_stride].reshape(R, sc_stride)

    def unpack(nib_blocks, dvals, nblk):
        # nib_blocks: (..., nblk, 16) packed, dvals broadcastable to (..., nblk)
        lo = (nib_blocks & 0x0F).astype(np.float32) - 7.5
        hi = (nib_blocks >> 4).astype(np.float32) - 7.5
        q = np.empty(nib_blocks.shape[:-1] + (32,), dtype=np.float32)
        q[..., 0::2] = lo
        q[..., 1::2] = hi
        # dvals shape (...,) -> expand to (..., nblk, 1)
        return q * np.asarray(dvals, dtype=np.float32)[..., None, None]

    parts = []
    if U:
        nb = nib[:, :U * 64].reshape(R, U, 4, 16)
        sb = sc[:, :U * 2].copy().reshape(R, U, 2).view(np.float16).reshape(R, U).astype(np.float32)
        parts.append(unpack(nb, sb, 4).reshape(R, U * 128))
    if tail:
        tb = nib[:, U * 64:].reshape(R, 1, 2, 16)
        ts = sc[:, U * 2:].copy().view(np.float16).reshape(R, 1).astype(np.float32)
        parts.append(unpack(tb, ts, 2).reshape(R, 64))
    w = np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
    return w.reshape(shape)

def nbytes_for(shape, dtype):
    n = 1
    for s in shape:
        n *= s
    if dtype == F32:
        return n * 4
    if dtype in (F16, BF16):
        return n * 2
    k = shape[-1]
    if dtype == Q4_0X:
        assert k % 64 == 0, f"last dim {k} not a multiple of 64 for {DTYPE_NAMES[dtype]}"
        R = n // k
        return R * ((k // 128) * 66 + ((k % 128) // 64) * 34)
    assert k % 32 == 0, f"last dim {k} not a multiple of 32 for {DTYPE_NAMES[dtype]}"
    return n // 32 * (Q8_BLK if dtype == Q8_0 else Q4_BLK)


def encode_tensor(a, dtype):
    import numpy as np
    a = np.ascontiguousarray(a)
    if dtype == F32:
        return np.ascontiguousarray(a, dtype=np.float32).tobytes()
    if dtype == BF16:
        f = a.astype(np.float32)
        u = f.view(np.uint32)
        u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
        return u.astype(np.uint16).tobytes()
    if dtype == F16:
        return a.astype(np.float16).tobytes()
    if dtype == Q8_0:
        return quant_q8_0(a)
    if dtype == Q4_0:
        return quant_q4_0(a)
    if dtype == Q4_0X:
        return quant_q4_0x(a)
    raise ValueError(dtype)


def write_uvs(path, tensors):
    """tensors: iterable of (name, ndarray, dtype_code) -> writes .uvs + .uvs.json"""
    import numpy as np
    entries = []
    blobs = []
    off = TABLE_OFF + ENTRY_SIZE * len(tensors)
    # first pass: compute layout so table size is known (len must be materialized)
    tensors = list(tensors)
    off = TABLE_OFF + ENTRY_SIZE * len(tensors)
    for name, arr, dtype in tensors:
        raw = encode_tensor(arr, dtype)
        shape = tuple(int(x) for x in arr.shape)
        assert len(shape) <= 4
        assert len(name.encode()) < 72
        assert len(raw) == nbytes_for(shape, dtype), (name, len(raw), shape, dtype)
        pad = (-off) % 64
        off += pad
        entries.append((name, shape, dtype, off, len(raw)))
        blobs.append((pad, raw))
        off += len(raw)
    file_size = off
    with open(path, "wb") as f:
        flags = 1 if any(e[2] in (Q8_0, Q4_0, Q4_0X) for e in entries) else 0
        f.write(HDR.pack(MAGIC, VERSION, len(entries), TABLE_OFF, 0, flags, file_size, b"\0" * 24))
        for name, shape, dtype, o, nb in entries:
            dims = list(shape) + [0] * (4 - len(shape))
            f.write(ENT.pack(name.encode(), dtype, len(shape), *dims, o, nb, 0, 0))
        for pad, raw in blobs:
            if pad:
                f.write(b"\0" * pad)
            f.write(raw)
    meta = {
        "magic": "UVS1", "version": VERSION, "file_size": file_size,
        "tensors": [{"name": n, "shape": list(s), "dtype": DTYPE_NAMES[d],
                     "offset": o, "nbytes": nb} for n, s, d, o, nb in entries],
    }
    with open(path + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def write_cfg(path, cfg):
    """Companion `<uvs>.cfg`, plain key=value lines (trivial to parse in asm/C)."""
    with open(path + ".cfg", "w") as f:
        for k in sorted(cfg):
            f.write(f"{k}={cfg[k]}\n")


class UVSFile:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        hdr = self.f.read(HDR.size)
        magic, ver, n, table_off, data_off, flags, fsize, _ = HDR.unpack(hdr)
        assert magic == MAGIC, magic
        assert ver == VERSION, ver
        self.n = n
        self.flags = flags
        self.file_size = fsize
        self.f.seek(table_off)
        self.index = {}
        self.entries = []
        for _ in range(n):
            e = ENT.unpack(self.f.read(ENT.size))
            name = e[0].split(b"\0", 1)[0].decode()
            dtype, ndim = e[1], e[2]
            dims = tuple(e[3:3 + ndim])
            offset, nbytes = e[7], e[8]
            self.index[name] = (dtype, dims, offset, nbytes)
            self.entries.append((name, dtype, dims, offset, nbytes))

    def raw(self, name):
        dtype, dims, off, nb = self.index[name]
        self.f.seek(off)
        return self.f.read(nb)

    def get(self, name):
        import numpy as np
        dtype, shape, _, _ = self.index[name]
        raw = self.raw(name)
        if dtype == F32:
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if dtype == BF16:
            u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            return u.view(np.float32).reshape(shape).copy()
        if dtype == F16:
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        if dtype == Q8_0:
            return dequant_q8_0(raw, shape)
        if dtype == Q4_0:
            return dequant_q4_0(raw, shape)
        if dtype == Q4_0X:
            return dequant_q4_0x(raw, shape)
        raise ValueError(dtype)

    def close(self):
        self.f.close()
