#!/usr/bin/env python3
"""Round 17 assembly: HOLD-ONLY composition from real frames.

No RIFE, no interpolation, no morphing. The timeline is the r13-r16
16-slot choreography with the r15 waypoint routing, rebuilt as a
sequence of real generated frames only: the 5 anchors adopted in r16
plus the 3 spare candidates that also passed r16 selection, the
spares alternated in as same-phase variants (guri1<->guri3 rub
oscillation, out2<->out1 across the repeated rest beats, mid1<->mid2
across the repeated waypoint/slot appearances).

Each block is held for N frames; every held frame is a bit-identical
copy of its composited anchor. Composite = the fix_r13.py seam
treatment (erode 3 + sigma 1.2 feather + band colour matching capped
at +-6, clip) applied per anchor at 704x1024, so everything outside
the arm-chain region stays pinned to the base exactly as in r13-r16.

Usage: assemble_r17.py   (run ON Studio with the ComfyUI venv python)
Output: ~/ComfyUI/r13_work/r17_fixed/f0001..f0091.png (704x1024)
"""
import os, sys
import numpy as np
from PIL import Image
from scipy import ndimage

W, H = 704, 1024
WORK = os.path.expanduser("~/ComfyUI/r13_work")

KF = {
    "guri1": "kf_r16guri1.png", "guri3": "kf_r16guri3.png",
    "deep1": "kf_r16deep1.png",
    "out2": "kf_r16out2.png", "out1": "kf_r16out1.png",
    "kupaa2": "kf_r16kupaa2.png",
    "mid1": "kf_r16mid1.png", "mid2": "kf_r16mid2.png",
}

# 27 blocks: (anchor, hold frames). Slots S0..S15 with waypoint
# insertions (guri>out / out>deep / deep>out via mid, deep>kupaa /
# deep>guri via out); S7+S8 kupaa merged into one long hold.
BLOCKS = [
    ("guri1", 3), ("guri3", 3), ("guri1", 3),          # S0 guri (rub)
    ("mid1", 3),                                       # wp guri>out
    ("out2", 3),                                       # S1
    ("mid2", 3),                                       # wp out>deep
    ("deep1", 4),                                      # S2
    ("mid1", 3),                                       # wp deep>out
    ("out1", 3),                                       # S3
    ("mid2", 3),                                       # S4
    ("out2", 3),                                       # S5
    ("mid1", 3),                                       # wp out>deep
    ("deep1", 4),                                      # S6
    ("out1", 3),                                       # wp deep>kupaa
    ("kupaa2", 7),                                     # S7+S8
    ("out2", 4),                                       # S9 (rest)
    ("mid2", 3),                                       # wp out>deep
    ("deep1", 4),                                      # S10
    ("mid1", 3),                                       # wp deep>out
    ("out1", 3),                                       # S11
    ("mid2", 3),                                       # S12
    ("out2", 3),                                       # S13
    ("mid1", 3),                                       # wp out>deep
    ("deep1", 4),                                      # S14
    ("out1", 3),                                       # wp deep>guri
    ("guri1", 4),                                      # S15
    ("guri3", 3),                                      # loop tail (rub)
]
total = sum(h for _, h in BLOCKS)
assert total == 91, total

# ---- verify all anchors first (round-6 lesson) ----
for name, fn in KF.items():
    p = os.path.join(WORK, fn)
    if not os.path.exists(p):
        print(f"MISSING ANCHOR {p}"); sys.exit(3)
    if Image.open(p).size != (832, 1216):
        print(f"BAD SIZE {p}"); sys.exit(3)
print("anchors verified:", len(KF), flush=True)

# ---- composite setup, identical math to fix_r13.py ----
base832 = Image.open(os.path.join(WORK, "r13_base.png")).convert("RGB")
base = np.asarray(base832.resize((W, H), Image.LANCZOS)).astype(np.float32)
m = np.asarray(Image.open(os.path.join(WORK, "r13_mask.png")).convert("L")) > 127
m = ndimage.binary_erosion(m, iterations=3)
soft832 = np.clip(ndimage.gaussian_filter(m.astype(np.float32), sigma=1.2), 0, 1)
soft = np.asarray(Image.fromarray((soft832 * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)).astype(np.float32) / 255.0
band = (soft > 0.03) & (soft < 0.97)
outside_soft = soft <= 0.001

def composite(anchor832):
    gen = np.asarray(anchor832.resize((W, H), Image.LANCZOS)).astype(np.float32)
    if band.any():
        off = np.clip((gen - base)[band].mean(axis=0), -6, 6)
        gen = np.clip(gen - off[None, None, :] * soft[..., None], 0, 255)
    out = np.clip(gen * soft[..., None] + base * (1 - soft[..., None]), 0, 255)
    return out.astype(np.uint8)

fixed = {}
max_out_soft = 0.0
for name, fn in KF.items():
    arr = composite(Image.open(os.path.join(WORK, fn)).convert("RGB"))
    d = np.abs(arr.astype(np.float32) - base)
    max_out_soft = max(max_out_soft, float(d[outside_soft].max()))
    fixed[name] = arr
print(f"max|anchor-base| where soft<=0.001 : {max_out_soft}", flush=True)

# ---- build the hold sequence ----
seq = []
for name, hold in BLOCKS:
    seq += [name] * hold
assert len(seq) == 91

out_dir = os.path.join(WORK, "r17_fixed")
os.makedirs(out_dir, exist_ok=True)
for old in os.listdir(out_dir):
    os.remove(os.path.join(out_dir, old))
for i, name in enumerate(seq):
    Image.fromarray(fixed[name]).save(os.path.join(out_dir, f"f{i + 1:04d}.png"))

# ---- verification: unique frames == distinct anchors used ----
uniq = {}
for i, name in enumerate(seq):
    uniq.setdefault(fixed[name].tobytes(), name)
used = sorted(set(seq))
print(f"frames: {len(seq)}  unique frames: {len(uniq)}  distinct anchors used: {len(used)} {used}")
assert len(uniq) == len(used) == 8
print("ASSEMBLE17_DONE", out_dir)
