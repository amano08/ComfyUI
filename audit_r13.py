#!/usr/bin/env python3
"""Round 13 audit: fixed-region identity + motion localisation.

1) Anchors (832x1216): max |kf - base| outside the hard chain mask
   (must be ~0; the paste-back guarantees it up to feather spill).
2) Final frames (704x1024, after fix_r13.py): same measurement for
   every frame, plus consecutive-frame mean|diff| in the face zone
   (must be 0.0 -- the face is outside the mask and pinned to P1) and
   in the hand/groin zone (the motion that should exist).
Run ON Studio with the ComfyUI venv python.
Usage: audit_r13.py <fixed_frames_dir> <kf_name> [kf_name ...]
"""
import glob, os, sys
import numpy as np
from PIL import Image

WORK = os.path.expanduser("~/ComfyUI/r13_work")
frames_dir = sys.argv[1]
kf_names = sys.argv[2:]

base832 = np.asarray(Image.open(os.path.join(WORK, "r13_base.png")).convert("RGB")).astype(np.float32)
hard832 = np.asarray(Image.open(os.path.join(WORK, "r13_mask.png")).convert("L")) > 127
out832 = ~hard832

print("== anchors (832x1216), max|kf-base| outside hard mask ==")
for n in kf_names:
    kf = np.asarray(Image.open(os.path.join(WORK, f"kf_{n}.png")).convert("RGB")).astype(np.float32)
    d = np.abs(kf - base832)
    print(f"  {n:10s} max {d[out832].max():.1f}   mean-inside {d[hard832].mean():.2f}")

W, H = 704, 1024
base = np.asarray(Image.open(os.path.join(WORK, "r13_base.png")).convert("RGB").resize((W, H), Image.LANCZOS)).astype(np.float32)
hard = np.asarray(Image.open(os.path.join(WORK, "r13_mask.png")).convert("L").resize((W, H), Image.NEAREST)) > 127
outm = ~hard

files = sorted(glob.glob(os.path.join(frames_dir, "f*.png")))
print(f"== final frames ({len(files)}), max|f-base| outside hard mask ==")
gmax = 0.0
prev = None
face_d, hand_d = [], []
# face zone (704x1024): x 290-420, y 55-215 ; hand/groin zone: x 270-470, y 520-730
for i, f in enumerate(files):
    fr = np.asarray(Image.open(f).convert("RGB")).astype(np.float32)
    d = np.abs(fr - base)
    gmax = max(gmax, float(d[outm].max()))
    if prev is not None:
        dd = np.abs(fr - prev)
        face_d.append(float(dd[55:215, 290:420].mean()))
        hand_d.append(float(dd[520:730, 270:470].mean()))
    prev = fr
print(f"  global max outside mask: {gmax}")
print(f"  face-zone consecutive mean|diff|: mean {np.mean(face_d):.4f} max {np.max(face_d):.4f}")
print(f"  hand-zone consecutive mean|diff|: mean {np.mean(hand_d):.3f} max {np.max(hand_d):.3f}")
print("AUDIT_DONE")
