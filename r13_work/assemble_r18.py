#!/usr/bin/env python3
"""Round 18 assembly: HOLD-ONLY composition from real frames (r17 method).

No RIFE, no interpolation, no morphing. The timeline is the r13-r17
16-slot choreography with the r15 waypoint routing, rebuilt as a
sequence of real generated frames only: the anchors adopted in r18
(pose-guided, new arm path), spares alternated in as same-phase
variants where selection produced them.

Anchor mapping comes from anchors_r18.json in the work dir:
  {"guri_a": "kf_r18guriX.png", "guri_b": ..., "deep": ..., 
   "out_a": ..., "out_b": ..., "kupaa": ..., "mid_a": ..., "mid_b": ...}
Missing *_b variants fall back to the *_a anchor. If a whole phase is
absent, its slots are substituted per the fallback table below and
the substitution is printed (never silently filled).

Composite = the fix_r13.py seam treatment (erode 3 + sigma 1.2
feather + band colour matching capped at +-6, clip) but with the
R18 mask, applied per anchor at 704x1024. Everything outside the
arm-chain region stays pinned to the base.

Usage: assemble_r18.py   (run ON Studio with the ComfyUI venv python)
Output: ~/ComfyUI/r13_work/r18_fixed/f0001..f0091.png (704x1024)
"""
import json, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage

W, H = 704, 1024
WORK = os.path.expanduser("~/ComfyUI/r13_work")

with open(os.path.join(WORK, "anchors_r18.json")) as fh:
    AMAP = json.load(fh)

# logical roles needed by the block list
ROLES = ["guri_a", "guri_b", "deep", "out_a", "out_b", "kupaa", "mid_a", "mid_b"]
KF = {}
for role in ROLES:
    fn = AMAP.get(role)
    if fn is None and role.endswith("_b"):
        fn = AMAP.get(role[:-2] + "_a")  # variant falls back to primary
    if fn is None:
        print(f"ROLE MISSING: {role}")
        KF[role] = None
    else:
        KF[role] = fn

# phase-absence fallback (announced, per round instructions):
# if a phase has no passing anchor at all, substitute the nearest
# state and say so. deep->mid (half insertion), kupaa->out (resting
# open), guri->out, mid->out, out->mid.
FALLBACK = {"deep": "mid_a", "kupaa": "out_a", "guri_a": "out_a",
            "guri_b": "out_a", "mid_a": "out_a", "mid_b": "out_a",
            "out_a": "mid_a", "out_b": "mid_a"}
for role in ROLES:
    if KF[role] is None:
        sub = FALLBACK[role]
        if AMAP.get(sub) is None and sub.endswith("_a"):
            sub = sub  # keep; verification below will fail loudly if unusable
        print(f"SUBSTITUTION: role {role} has no anchor -> using role {sub} ({AMAP.get(sub)})")
        KF[role] = AMAP.get(sub)

# 27 blocks: (role, hold frames) -- identical rhythm to r17.
BLOCKS = [
    ("guri_a", 3), ("guri_b", 3), ("guri_a", 3),        # S0 guri (rub)
    ("mid_a", 3),                                       # wp guri>out
    ("out_a", 3),                                       # S1
    ("mid_b", 3),                                       # wp out>deep
    ("deep", 4),                                        # S2
    ("mid_a", 3),                                       # wp deep>out
    ("out_b", 3),                                       # S3
    ("mid_b", 3),                                       # S4
    ("out_a", 3),                                       # S5
    ("mid_a", 3),                                       # wp out>deep
    ("deep", 4),                                        # S6
    ("out_b", 3),                                       # wp deep>kupaa
    ("kupaa", 7),                                       # S7+S8
    ("out_a", 4),                                       # S9 (rest)
    ("mid_b", 3),                                       # wp out>deep
    ("deep", 4),                                        # S10
    ("mid_a", 3),                                       # wp deep>out
    ("out_b", 3),                                       # S11
    ("mid_b", 3),                                       # S12
    ("out_a", 3),                                       # S13
    ("mid_a", 3),                                       # wp out>deep
    ("deep", 4),                                        # S14
    ("out_b", 3),                                       # wp deep>guri
    ("guri_a", 4),                                      # S15
    ("guri_b", 3),                                      # loop tail (rub)
]
total = sum(h for _, h in BLOCKS)
assert total == 91, total

# ---- verify all anchors first (round-6 lesson) ----
files = sorted(set(v for v in KF.values() if v))
for fn in files:
    p = os.path.join(WORK, fn)
    if not os.path.exists(p):
        print(f"MISSING ANCHOR {p}"); sys.exit(3)
    if Image.open(p).size != (832, 1216):
        print(f"BAD SIZE {p}"); sys.exit(3)
print("anchors verified:", len(files), files, flush=True)

# ---- composite setup, identical math to fix_r13.py, R18 mask ----
base832 = Image.open(os.path.join(WORK, "r13_base.png")).convert("RGB")
base = np.asarray(base832.resize((W, H), Image.LANCZOS)).astype(np.float32)
m = np.asarray(Image.open(os.path.join(WORK, "r18_mask.png")).convert("L")) > 127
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
for fn in files:
    arr = composite(Image.open(os.path.join(WORK, fn)).convert("RGB"))
    d = np.abs(arr.astype(np.float32) - base)
    max_out_soft = max(max_out_soft, float(d[outside_soft].max()))
    fixed[fn] = arr
print(f"max|anchor-base| where soft<=0.001 : {max_out_soft}", flush=True)

# ---- build the hold sequence ----
seq = []
for role, hold in BLOCKS:
    seq += [KF[role]] * hold
assert len(seq) == 91

out_dir = os.path.join(WORK, "r18_fixed")
os.makedirs(out_dir, exist_ok=True)
for old in os.listdir(out_dir):
    os.remove(os.path.join(out_dir, old))
for i, fn in enumerate(seq):
    Image.fromarray(fixed[fn]).save(os.path.join(out_dir, f"f{i + 1:04d}.png"))

# ---- verification: unique frames == distinct anchors used ----
uniq = {}
for fn in seq:
    uniq.setdefault(fixed[fn].tobytes(), fn)
used = sorted(set(seq))
print(f"frames: {len(seq)}  unique frames: {len(uniq)}  distinct anchors used: {len(used)} {used}")
assert len(uniq) == len(used)
print("ASSEMBLE18_DONE", out_dir)
