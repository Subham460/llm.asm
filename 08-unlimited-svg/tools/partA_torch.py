#!/usr/bin/env python3
"""Part A reference (CPU, PyTorch) - image -> 273 x 1280 vectors (base 1024).

Implements the DeepEncoder path of baidu/Unlimited-SVG from the safetensors
weights (vision tensors only):
    preprocess (white alpha flatten, pad gray 127, bicubic, mean=std=0.5)
    SAM-ViT-B (window 14, global layers 2/5/8/11, neck 1x1+3x3, net_2/3 /4)
    CLIP-L/14 transformer over the 256 SAM tokens (+cls, dropped)
    concat [CLIP 1024 | SAM 1024] -> projector 2048->1280
    16x16 grid, append image_newline per row (16x17=272), append view_seperator
    -> 273 x 1280 f32 vectors.

At base_size=image_size=1024, crop_mode=False, a <=1024 image needs no local
patches (with a 2048 image the grid is 32x32 -> 1057 vectors; set --size 2048).

  python3 tools/partA_torch.py --model weights/model.safetensors \
      --image assets/circles.png --out build/circles.vectors.npy
"""
import argparse
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors import safe_open

GLOBAL_ATTN = (2, 5, 8, 11)
SAM_DIM, SAM_HEADS, SAM_HD = 768, 12, 64
CLIP_DIM, CLIP_HEADS, CLIP_HD = 1024, 16, 64


def flatten_alpha(im):
    if im.mode not in ("RGBA", "LA", "PA") and "transparency" not in im.info:
        return im.convert("RGB")
    rgba = im.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def preprocess(path, size):
    im = Image.open(path)
    im = ImageOps.pad(flatten_alpha(im), (size, size),
                      method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    a = np.asarray(im, dtype=np.float32) / 255.0
    a = (a - 0.5) / 0.5
    return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).contiguous()


def load_vision_weights(path):
    w = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith(("model.sam_model.", "model.vision_model.",
                             "model.projector.", "model.image_newline",
                             "model.view_seperator")):
                w[k[len("model."):]] = f.get_tensor(k).to(torch.float32)
    return w


def ln(x, w, b, eps):
    return F.layer_norm(x, (x.shape[-1],), w, b, eps)


def ln2d(x, w, b, eps=1e-6):
    u = x.mean(1, keepdim=True)
    s = (x - u).pow(2).mean(1, keepdim=True)
    x = (x - u) / torch.sqrt(s + eps)
    return w[:, None, None] * x + b[:, None, None]


def get_rel_pos(q_size, k_size, rel_pos):
    max_rel_dist = 2 * max(q_size, k_size) - 1
    if rel_pos.shape[0] != max_rel_dist:
        rel = rel_pos.float().reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1)
        rel = F.interpolate(rel, size=max_rel_dist, mode="linear")
        rel_resized = rel.reshape(-1, max_rel_dist).permute(1, 0)
    else:
        rel_resized = rel_pos
    q_coords = torch.arange(q_size)[:, None] * max(k_size / q_size, 1.0)
    k_coords = torch.arange(k_size)[None, :] * max(q_size / k_size, 1.0)
    rel_coords = (q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)
    return rel_resized[rel_coords.long()]


def sam_attention(x, w, pre, h, ww):
    # x: [B, S, 768] where B is batch*windows, S=h*ww.
    # Chunked over queries so 128x128 global attention stays within CPU RAM.
    B, S, _ = x.shape
    qkv = F.linear(x, w[pre + "attn.qkv.weight"], w[pre + "attn.qkv.bias"])
    qkv = qkv.reshape(B, S, 3, SAM_HEADS, SAM_HD).permute(2, 0, 3, 1, 4)
    q = qkv[0].reshape(B * SAM_HEADS, S, SAM_HD)
    k = qkv[1].reshape(B * SAM_HEADS, S, SAM_HD)
    v = qkv[2].reshape(B * SAM_HEADS, S, SAM_HD)

    Rh = get_rel_pos(h, h, w[pre + "attn.rel_pos_h"])      # [h, hd]
    Rw = get_rel_pos(ww, ww, w[pre + "attn.rel_pos_w"])    # [ww, hd]
    rq = q.reshape(B * SAM_HEADS, h, ww, SAM_HD)
    rel_h = torch.einsum("bhwc,hkc->bhwk", rq, Rh).reshape(B * SAM_HEADS, S, h)
    rel_w = torch.einsum("bhwc,wkc->bhwk", rq, Rw).reshape(B * SAM_HEADS, S, ww)

    q = q.reshape(B, SAM_HEADS, S, SAM_HD)
    k = k.reshape(B, SAM_HEADS, S, SAM_HD)
    v = v.reshape(B, SAM_HEADS, S, SAM_HD)
    scale = 1.0 / math.sqrt(SAM_HD)
    out = torch.empty_like(q)
    chunk = 128
    for s in range(0, S, chunk):
        e = min(s + chunk, S)
        c = e - s
        sc = torch.matmul(q[:, :, s:e, :], k.transpose(-1, -2)) * scale
        rh = rel_h.reshape(B, SAM_HEADS, S, h)[:, :, s:e, :]
        rw = rel_w.reshape(B, SAM_HEADS, S, ww)[:, :, s:e, :]
        bias = (rh.unsqueeze(-1) + rw.unsqueeze(-2)).reshape(B, SAM_HEADS, c, S)
        sc.add_(bias)
        sc = torch.softmax(sc, dim=-1)
        out[:, :, s:e, :] = torch.matmul(sc, v)
    out = out.reshape(B, SAM_HEADS, S, SAM_HD).permute(0, 2, 1, 3).reshape(B, S, SAM_DIM)
    return F.linear(out, w[pre + "attn.proj.weight"], w[pre + "attn.proj.bias"])


def sam_forward(pix, w):
    x = F.conv2d(pix, w["sam_model.patch_embed.proj.weight"],
                 w["sam_model.patch_embed.proj.bias"], stride=16)
    x = x.permute(0, 2, 3, 1).contiguous()          # [1,h,w,768]
    h, ww = x.shape[1], x.shape[2]
    pos = w["sam_model.pos_embed"]                  # [1,64,64,768]
    if pos.shape[1] != h:
        p = pos.permute(0, 3, 1, 2).float()
        p = F.interpolate(p, size=(h, ww), mode="bicubic",
                          antialias=True, align_corners=False)
        pos = p.permute(0, 2, 3, 1)
    x = x + pos
    for i in range(12):
        pre = f"sam_model.blocks.{i}."
        shortcut = x
        xn = ln(x, w[pre + "norm1.weight"], w[pre + "norm1.bias"], 1e-6)
        if i in GLOBAL_ATTN:
            out = sam_attention(xn.reshape(1, h * ww, SAM_DIM), w, pre, h, ww)
            attn = out.reshape(1, h, ww, SAM_DIM)
        else:
            ws = 14
            pad_h = (ws - h % ws) % ws
            pad_w = (ws - ww % ws) % ws
            if pad_h or pad_w:
                xn = F.pad(xn, (0, 0, 0, pad_w, 0, pad_h))
            Hp, Wp = h + pad_h, ww + pad_w
            win = xn.reshape(1, Hp // ws, ws, Wp // ws, ws, SAM_DIM)
            win = win.permute(0, 1, 3, 2, 4, 5).contiguous().reshape(-1, ws * ws, SAM_DIM)
            out = sam_attention(win, w, pre, ws, ws)
            nw = Hp // ws * (Wp // ws)
            out = out.reshape(1, Hp // ws, Wp // ws, ws, ws, SAM_DIM)
            out = out.permute(0, 1, 3, 2, 4, 5).contiguous().reshape(1, Hp, Wp, SAM_DIM)
            attn = out[:, :h, :ww, :]
        x = shortcut + attn
        xn = ln(x, w[pre + "norm2.weight"], w[pre + "norm2.bias"], 1e-6)
        mlp = F.linear(xn, w[pre + "mlp.lin1.weight"], w[pre + "mlp.lin1.bias"])
        mlp = F.gelu(mlp)
        mlp = F.linear(mlp, w[pre + "mlp.lin2.weight"], w[pre + "mlp.lin2.bias"])
        x = x + mlp

    t = x.permute(0, 3, 1, 2).contiguous()          # [1,768,h,w]
    t = F.conv2d(t, w["sam_model.neck.0.weight"])
    t = ln2d(t, w["sam_model.neck.1.weight"], w["sam_model.neck.1.bias"])
    t = F.conv2d(t, w["sam_model.neck.2.weight"], padding=1)
    t = ln2d(t, w["sam_model.neck.3.weight"], w["sam_model.neck.3.bias"])
    t = F.conv2d(t, w["sam_model.net_2.weight"], stride=2, padding=1)
    t = F.conv2d(t, w["sam_model.net_3.weight"], stride=2, padding=1)
    return t                                        # [1,1024,h/4,w/4]


def clip_pos_interp(pos_weight, tgt_grid):
    # pos_weight: [257,1024] = cls + 16x16; returns [1, 1+tgt^2, 1024]
    cls = pos_weight[:1].unsqueeze(0)               # [1,1,1024]
    grid = pos_weight[1:].reshape(16, 16, CLIP_DIM)
    if tgt_grid != 16:
        g = grid.permute(2, 0, 1).unsqueeze(0).float()   # [1,1024,16,16]
        g = F.interpolate(g, size=(tgt_grid, tgt_grid), mode="bicubic",
                          antialias=True, align_corners=False)
        grid = g[0].permute(1, 2, 0)
    grid = grid.reshape(-1, CLIP_DIM)
    return torch.cat([cls, grid.unsqueeze(0)], dim=1)


def clip_forward(patch_embeds, w):
    B = patch_embeds.shape[0]
    grid = patch_embeds.shape[-1]
    x = patch_embeds.flatten(2).transpose(1, 2)     # [B,256,1024]
    cls = w["vision_model.embeddings.class_embedding"].view(1, 1, CLIP_DIM).expand(B, 1, CLIP_DIM)
    x = torch.cat([cls, x], dim=1)
    pos = clip_pos_interp(w["vision_model.embeddings.position_embedding.weight"], grid)
    x = x + pos
    x = ln(x, w["vision_model.pre_layrnorm.weight"],
           w["vision_model.pre_layrnorm.bias"], 1e-5)
    for i in range(24):
        pre = f"vision_model.transformer.layers.{i}."
        h = ln(x, w[pre + "layer_norm1.weight"], w[pre + "layer_norm1.bias"], 1e-5)
        qkv = F.linear(h, w[pre + "self_attn.qkv_proj.weight"],
                       w[pre + "self_attn.qkv_proj.bias"])
        qkv = qkv.reshape(B, h.shape[1], 3, CLIP_HEADS, CLIP_HD).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        out = out.permute(0, 2, 1, 3).reshape(B, h.shape[1], CLIP_DIM)
        out = F.linear(out, w[pre + "self_attn.out_proj.weight"],
                       w[pre + "self_attn.out_proj.bias"])
        x = x + out
        h = ln(x, w[pre + "layer_norm2.weight"], w[pre + "layer_norm2.bias"], 1e-5)
        h = F.linear(h, w[pre + "mlp.fc1.weight"], w[pre + "mlp.fc1.bias"])
        h = h * torch.sigmoid(1.702 * h)
        h = F.linear(h, w[pre + "mlp.fc2.weight"], w[pre + "mlp.fc2.bias"])
        x = x + h
    return x                                        # [B, 1+grid^2, 1024]


def partA(image_path, weights, size=1024):
    pix = preprocess(image_path, size)
    sam = sam_forward(pix, weights)                 # [1,1024,grid,grid]
    clip = clip_forward(sam, weights)               # [1,1+grid^2,1024]
    feat = torch.cat([clip[:, 1:], sam.flatten(2).permute(0, 2, 1)], dim=-1)
    proj = F.linear(feat, weights["projector.layers.weight"],
                    weights["projector.layers.bias"])   # [1,grid^2,1280]
    grid = sam.shape[-1]
    g = proj.reshape(grid, grid, 1280)
    nline = weights["image_newline"].reshape(1, 1, 1280).expand(grid, 1, 1280)
    g = torch.cat([g, nline], dim=1).reshape(grid * (grid + 1), 1280)
    vsep = weights["view_seperator"].reshape(1, 1280)
    out = torch.cat([g, vsep], dim=0)               # [grid*(grid+1)+1, 1280]
    return out.numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="weights/model.safetensors")
    ap.add_argument("--image", required=True)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--out", default="build/image.vectors.npy")
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 2)
    w = load_vision_weights(args.model)
    print(f"loaded {len(w)} vision tensors", flush=True)
    with torch.inference_mode():
        v = partA(args.image, w, args.size)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.save(args.out, v)
    print(f"wrote {args.out}: {v.shape} float32, range [{v.min():.3f}, {v.max():.3f}]")


if __name__ == "__main__":
    main()
