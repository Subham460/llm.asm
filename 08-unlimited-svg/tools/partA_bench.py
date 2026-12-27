#!/usr/bin/env python3
"""Measure the raw Part A (image -> 1057x1280 vectors) CPU baseline.

This is a measurement-only harness around the existing PyTorch reference in
tools/partA_torch.py. It does not change the model math or the decoder path.

  python3 tools/partA_bench.py \
      --model /content/weights/model.safetensors \
      --image assets/circles.png --size 2048 \
      --out-dir output/partA-baseline

Writes:
  <out-dir>/vectors.npy   Part A vectors handed to Part B ([1057,1280] at 2048)
  <out-dir>/meta.json     machine-readable timings, environment and checksums
"""
import argparse
import hashlib
import json
import os
import platform
import resource
import socket
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
PROCESS_T0 = time.perf_counter()
import partA_torch as A  # noqa: E402


def peak_rss_bytes():
    """Peak resident set size of this process (Linux ru_maxrss is in KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def cpu_name():
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def mem_total_bytes():
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def run_once(image, size, w, out_dir, run_index, save=True):
    """One full Part A pass, split at the reference function boundaries."""
    timings = {}

    t0 = time.perf_counter()
    c0 = time.process_time()
    pix = A.preprocess(image, size)
    timings["preprocess_s"] = time.perf_counter() - t0
    timings["preprocess_cpu_s"] = time.process_time() - c0

    with torch.inference_mode():
        t0 = time.perf_counter()
        c0 = time.process_time()
        sam = A.sam_forward(pix, w)                 # [1,1024,grid,grid]
        timings["sam_s"] = time.perf_counter() - t0
        timings["sam_cpu_s"] = time.process_time() - c0

        t0 = time.perf_counter()
        c0 = time.process_time()
        clip = A.clip_forward(sam, w)               # [1,1+grid^2,1024]
        timings["clip_s"] = time.perf_counter() - t0
        timings["clip_cpu_s"] = time.process_time() - c0

        # concat + projector + image_newline + view_seperator (same math as
        # partA_torch.partA, split out so its cost is visible).
        t0 = time.perf_counter()
        c0 = time.process_time()
        feat = torch.cat([clip[:, 1:], sam.flatten(2).permute(0, 2, 1)], dim=-1)
        proj = F.linear(feat, w["projector.layers.weight"],
                        w["projector.layers.bias"])
        grid = sam.shape[-1]
        g = proj.reshape(grid, grid, 1280)
        nline = w["image_newline"].reshape(1, 1, 1280).expand(grid, 1, 1280)
        g = torch.cat([g, nline], dim=1).reshape(grid * (grid + 1), 1280)
        vsep = w["view_seperator"].reshape(1, 1280)
        out = torch.cat([g, vsep], dim=0).contiguous()
        vec = out.numpy().astype(np.float32, copy=False)
        timings["contract_s"] = time.perf_counter() - t0
        timings["contract_cpu_s"] = time.process_time() - c0

    vec_path = os.path.join(out_dir, "vectors.npy")
    t0 = time.perf_counter()
    c0 = time.process_time()
    if save:
        np.save(vec_path, vec)
    timings["export_s"] = time.perf_counter() - t0
    timings["export_cpu_s"] = time.process_time() - c0

    timings["run_wall_s"] = (
        timings["preprocess_s"] + timings["sam_s"] + timings["clip_s"] +
        timings["contract_s"] + timings["export_s"]
    )
    timings["run_cpu_s"] = (
        timings["preprocess_cpu_s"] + timings["sam_cpu_s"] +
        timings["clip_cpu_s"] + timings["contract_cpu_s"] +
        timings["export_cpu_s"]
    )
    timings["peak_rss_bytes"] = peak_rss_bytes()
    timings["vectors_shape"] = list(vec.shape)
    timings["vectors_dtype"] = str(vec.dtype)
    timings["vectors_min"] = float(vec.min())
    timings["vectors_max"] = float(vec.max())
    timings["vectors_mean"] = float(vec.mean())
    timings["vectors_sha256"] = hashlib.sha256(vec.tobytes()).hexdigest()
    timings["vectors_path"] = vec_path if save else None
    print(
        f"run {run_index}: preprocess={timings['preprocess_s']:.2f}s "
        f"sam={timings['sam_s']:.2f}s clip={timings['clip_s']:.2f}s "
        f"contract={timings['contract_s']:.2f}s export={timings['export_s']:.2f}s "
        f"total={timings['run_wall_s']:.2f}s "
        f"peak_rss={timings['peak_rss_bytes'] / 2**30:.2f}GiB",
        flush=True,
    )
    return timings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/content/weights/model.safetensors")
    ap.add_argument("--image", required=True)
    ap.add_argument("--size", type=int, default=2048,
                    help="square Part A input size (1024 -> 273 rows, 2048 -> 1057 rows)")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "output", "partA-baseline"))
    ap.add_argument("--repeat", type=int, default=1,
                    help="timed passes in this process (weights are loaded once)")
    ap.add_argument("--threads", type=int, default=0,
                    help="torch intra-op threads (default: all visible CPUs)")
    ap.add_argument("--label", default="raw-baseline")
    args = ap.parse_args()

    threads = args.threads or (os.cpu_count() or 2)
    torch.set_num_threads(threads)
    os.makedirs(args.out_dir, exist_ok=True)

    meta = {
        "format": "partA-cpu-baseline-v1",
        "label": args.label,
        "part": "A (image -> vectors)",
        "engine": "tools/partA_torch.py (PyTorch CPU reference, unoptimized baseline)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "cpu_model": cpu_name(),
        "cpu_count": os.cpu_count(),
        "mem_total_bytes": mem_total_bytes(),
        "model": os.path.abspath(args.model),
        "image": os.path.abspath(args.image),
        "size": args.size,
        "repeat": args.repeat,
    }

    print(f"loading vision tensors from {args.model} ...", flush=True)
    t0 = time.perf_counter()
    c0 = time.process_time()
    w = A.load_vision_weights(args.model)
    load_s = time.perf_counter() - t0
    load_cpu_s = time.process_time() - c0
    meta["weight_load_s"] = load_s
    meta["weight_load_cpu_s"] = load_cpu_s
    meta["vision_tensor_count"] = len(w)
    meta["vision_f32_bytes"] = int(sum(v.numel() * 4 for v in w.values()))
    meta["peak_rss_after_load_bytes"] = peak_rss_bytes()
    print(f"loaded {len(w)} vision tensors in {load_s:.2f}s", flush=True)

    runs = []
    for i in range(args.repeat):
        runs.append(run_once(args.image, args.size, w, args.out_dir, i))
    meta["runs"] = runs
    meta["output_vectors"] = os.path.join(os.path.abspath(args.out_dir), "vectors.npy")
    meta["process_wall_s"] = time.perf_counter() - PROCESS_T0
    meta["process_cpu_s"] = time.process_time()
    meta["process_peak_rss_bytes"] = peak_rss_bytes()
    meta_path = os.path.join(args.out_dir, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    print(f"wrote {meta_path}", flush=True)
    print(f"wrote {meta['output_vectors']}", flush=True)


if __name__ == "__main__":
    main()
