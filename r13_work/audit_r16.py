#!/usr/bin/env python3
"""Round 15 audit: fixed-region identity + motion localisation + groin
state change, extended to the materialised midpoints.

1) Anchors and mids (832x1216): max |img - base| outside the hard chain
   mask (paste-back guarantee, ~0 up to feather spill).
2) Final frames (704x1024, after fix): global max outside mask for all
   frames; consecutive-frame mean|diff| in the face zone (must be 0.0)
   and hand/groin zone; per-anchor-frame mean|diff vs base| in the
   groin zone (the state change that must survive the repair).
Run ON Studio with the ComfyUI venv python.
Usage: audit_r15.py <fixed_frames_dir>
"""
import glob, os, sys
import numpy as np
from PIL import Image

WORK = os.path.expanduser("~/ComfyUI/r13_work")
frames_dir = sys.argv[1]

base832 = np.asarray(Image.open(os.path.join(WORK, "r13_base.png")).convert("RGB")).astype(np.float32)
hard832 = np.asarray(Image.open(os.path.join(WORK, "r13_mask.png")).convert("L")) > 127
out832 = ~hard832

print("== anchors + mids (832x1216), max|img-base| outside hard mask ==")
names = ["kf_r16guri1", "kf_r16deep1", "kf_r16out2", "kf_r16kupaa2", "kf_r16mid1"]
names += [os.path.splitext(os.path.basename(p))[0]
          for p in sorted(glob.glob(os.path.join(WORK, "mid16_*.png")))]
for n in names:
    p = os.path.join(WORK, f"{n}.png")
    if not os.path.exists(p):
        print(f"  {n:14s} MISSING"); continue
    im = np.asarray(Image.open(p).convert("RGB")).astype(np.float32)
    d = np.abs(im - base832)
    print(f"  {n:14s} max {d[out832].max():.1f}   mean-inside {d[hard832].mean():.2f}")

W, H = 704, 1024
base = np.asarray(Image.open(os.path.join(WORK, "r13_base.png")).convert("RGB").resize((W, H), Image.LANCZOS)).astype(np.float32)
hard = np.asarray(Image.open(os.path.join(WORK, "r13_mask.png")).convert("L").resize((W, H), Image.NEAREST)) > 127
outm = ~hard

files = sorted(glob.glob(os.path.join(frames_dir, "f*.png")))
print(f"== final frames ({len(files)}) ==")
gmax = 0.0
prev = None
face_d, hand_d = [], []
groin_anchor = []
for i, f in enumerate(files):
    fr = np.asarray(Image.open(f).convert("RGB")).astype(np.float32)
    d = np.abs(fr - base)
    gmax = max(gmax, float(d[outm].max()))
    if i % 6 == 0:  # anchor frames
        groin_anchor.append((i + 1, float(d[520:730, 270:470].mean())))
    if prev is not None:
        dd = np.abs(fr - prev)
        face_d.append(float(dd[55:215, 290:420].mean()))
        hand_d.append(float(dd[520:730, 270:470].mean()))
    prev = fr
print(f"  global max outside mask: {gmax}")
print(f"  face-zone consecutive mean|diff|: mean {np.mean(face_d):.4f} max {np.max(face_d):.4f}")
print(f"  hand-zone consecutive mean|diff|: mean {np.mean(hand_d):.3f} max {np.max(hand_d):.3f}")
print("  groin-zone mean|f-base| at anchor frames:")
for fno, v in groin_anchor:
    print(f"    f{fno:03d}: {v:.2f}")
print("AUDIT15_DONE")
