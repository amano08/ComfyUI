#!/usr/bin/env python3
"""Round 19 assembly: HOLD-ONLY composition from real frames (r17 method).

No RIFE, no interpolation, no morphing, and -- unlike r13-r18 -- NO
pixel-lock composite: r19 anchors are full-frame generations, so each
anchor is used exactly as drawn (only resized 832x1216 -> 704x1024).

Anchor mapping comes from anchors_r19.json in this script's dir:
  {"guri_a": "kf_r19guriX.png", "guri_b": ..., "deep": ...,
   "out_a": ..., "out_b": ..., "kupaa": ..., "mid_a": ..., "mid_b": ...}
Missing *_b variants fall back to the *_a anchor. If a whole phase is
absent, its slots are substituted per the fallback table below and
the substitution is printed (never silently filled).

Usage: assemble_r19.py [workdir]   (default: this script's dir)
Output: <workdir>/r19_frames/f0001..f0091.png (704x1024)
"""
import json, os, sys
import numpy as np
from PIL import Image

W, H = 704, 1024
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = sys.argv[1] if len(sys.argv) > 1 else HERE

with open(os.path.join(WORK, "anchors_r19.json")) as fh:
    AMAP = json.load(fh)

ROLES = ["guri_a", "guri_b", "deep", "out_a", "out_b", "kupaa", "mid_a", "mid_b"]
KF = {}
for role in ROLES:
    fn = AMAP.get(role)
    if fn is None and role.endswith("_b"):
        fn = AMAP.get(role[:-2] + "_a")
    if fn is None:
        print(f"ROLE MISSING: {role}")
        KF[role] = None
    else:
        KF[role] = fn

FALLBACK = {"deep": "mid_a", "kupaa": "out_a", "guri_a": "out_a",
            "guri_b": "out_a", "mid_a": "out_a", "mid_b": "out_a",
            "out_a": "mid_a", "out_b": "mid_a"}
for role in ROLES:
    if KF[role] is None:
        sub = FALLBACK[role]
        print(f"SUBSTITUTION: role {role} has no anchor -> using role {sub} ({AMAP.get(sub)})")
        KF[role] = AMAP.get(sub)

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

files = sorted(set(v for v in KF.values() if v))
for fn in files:
    p = os.path.join(WORK, fn)
    if not os.path.exists(p):
        print(f"MISSING ANCHOR {p}"); sys.exit(3)
    if Image.open(p).size != (832, 1216):
        print(f"BAD SIZE {p}"); sys.exit(3)
print("anchors verified:", len(files), files, flush=True)

resized = {fn: np.asarray(Image.open(os.path.join(WORK, fn)).convert("RGB")
                          .resize((W, H), Image.LANCZOS)) for fn in files}

seq = []
for role, hold in BLOCKS:
    seq += [KF[role]] * hold
assert len(seq) == 91

out_dir = os.path.join(WORK, "r19_frames")
os.makedirs(out_dir, exist_ok=True)
for old in os.listdir(out_dir):
    os.remove(os.path.join(out_dir, old))
for i, fn in enumerate(seq):
    Image.fromarray(resized[fn]).save(os.path.join(out_dir, f"f{i + 1:04d}.png"))

uniq = {}
for fn in seq:
    uniq.setdefault(resized[fn].tobytes(), fn)
used = sorted(set(seq))
print(f"frames: {len(seq)}  unique frames: {len(uniq)}  distinct anchors used: {len(used)} {used}")
assert len(uniq) == len(used)
print("ASSEMBLE19_DONE", out_dir)
