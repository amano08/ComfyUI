#!/usr/bin/env python3
"""Round 13 final composite: pin everything outside the arm-chain
region back to P1 in the RIFE-interpolated frames.

RIFE morphs the whole frame, so even regions that are pixel-identical
in every anchor can drift by a few LSBs. This composite applies the
same seam treatment as the keyframe paste-back (erode 3 + sigma 1.2
feather + band colour matching capped at +-6, clip) with the chain
mask: out = gen*soft + base*(1-soft). Where soft == 0 the output is
bit-identical to the base by construction; the script verifies that.
Usage: fix_r13.py <interp_glob> <out_dir>
Run ON Studio with the ComfyUI venv python. Frames are 704x1024.
"""
import glob, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage

W, H = 704, 1024
WORK = os.path.expanduser("~/ComfyUI/r13_work")
pattern, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)

frames = sorted(glob.glob(pattern))
if len(frames) != 91:
    print(f"EXPECTED 91 FRAMES, GOT {len(frames)}"); sys.exit(2)

base832 = Image.open(os.path.join(WORK, "r13_base.png")).convert("RGB")
base = np.asarray(base832.resize((W, H), Image.LANCZOS)).astype(np.float32)

m = np.asarray(Image.open(os.path.join(WORK, "r13_mask.png")).convert("L")) > 127
m = ndimage.binary_erosion(m, iterations=3)
soft832 = np.clip(ndimage.gaussian_filter(m.astype(np.float32), sigma=1.2), 0, 1)
soft = np.asarray(Image.fromarray((soft832 * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)).astype(np.float32) / 255.0
hard = np.asarray(Image.open(os.path.join(WORK, "r13_mask.png")).convert("L").resize((W, H), Image.NEAREST)) > 127
band = (soft > 0.03) & (soft < 0.97)
outside_soft = soft <= 0.001
outside_hard = ~hard

max_out_soft = 0.0
max_out_hard = 0.0
for i, f in enumerate(frames):
    gen = np.asarray(Image.open(f).convert("RGB")).astype(np.float32)
    if band.any():
        off = np.clip((gen - base)[band].mean(axis=0), -6, 6)
        gen = np.clip(gen - off[None, None, :] * soft[..., None], 0, 255)
    out = np.clip(gen * soft[..., None] + base * (1 - soft[..., None]), 0, 255)
    d = np.abs(out - base)
    if outside_soft.any():
        max_out_soft = max(max_out_soft, float(d[outside_soft].max()))
    if outside_hard.any():
        max_out_hard = max(max_out_hard, float(d[outside_hard].max()))
    Image.fromarray(out.astype(np.uint8)).save(os.path.join(out_dir, f"f{i + 1:04d}.png"))

print(f"frames fixed: {len(frames)}")
print(f"max|out-base| where soft<=0.001 : {max_out_soft}")
print(f"max|out-base| where hard==0     : {max_out_hard}")
print("FIX_DONE", out_dir)
