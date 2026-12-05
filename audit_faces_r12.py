#!/usr/bin/env python3
"""Round 12 motion audit: face-identity continuity across all frames.

For every frame of the delivered sequence, crop the face region,
reduce to a small grayscale vector, and measure:
  - consecutive-frame Pearson correlation (identity cliff detector)
  - values at anchor-slot boundaries (where r11's faces broke)
  - each frame vs frame 1 (global drift reference)
A coherent single-person animation keeps consecutive correlation
high everywhere; a face swap / warp shows up as a localised cliff.

Usage: audit_faces_r12.py <frame_glob> [face_box x0,y0,x1,y1]
Run on the VM with system python3 (PIL + numpy).
"""
import glob, sys
import numpy as np
from PIL import Image

BOX = (265, 35, 465, 285)
if len(sys.argv) > 2:
    BOX = tuple(int(v) for v in sys.argv[2].split(","))

files = sorted(glob.glob(sys.argv[1]))
assert len(files) == 91, len(files)


def face_vec(path):
    im = Image.open(path).convert("L").crop(BOX).resize((80, 100), Image.LANCZOS)
    v = np.asarray(im, dtype=np.float64).ravel()
    return v - v.mean()


vecs = [face_vec(f) for f in files]


def pearson(a, b):
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d else 1.0


consec = []
for i in range(len(vecs)):
    j = (i + 1) % len(vecs)  # includes the loop wrap 91->1
    consec.append((pearson(vecs[i], vecs[j]), i + 1, j + 1))

vs_first = [pearson(vecs[0], v) for v in vecs]

print(f"frames={len(files)} box={BOX}")
arr = np.array([c[0] for c in consec])
print(f"consecutive Pearson: mean={arr.mean():.4f} min={arr.min():.4f} "
      f"p5={np.percentile(arr, 5):.4f}")
print("lowest 12 consecutive transitions (corr, from->to):")
for c, a, b in sorted(consec)[:12]:
    print(f"  {c:.4f}  f{a:03d}->f{b:03d}")
print("slot-boundary transitions (into a new anchor):")
for k in range(15):
    a = 6 * k  # frame index (0-based) of last frame of slot k-1... see below
# slot k occupies frames 6k+1 .. 6k+6 (1-based); boundary into slot k+1
# is transition f(6k+6) -> f(6k+7); wrap boundary is f091 -> f001.
for k in range(14):
    frm = 6 * k + 6
    c = consec[frm - 1][0]
    print(f"  S{k}->S{k+1}: f{frm:03d}->f{frm+1:03d} corr={c:.4f}")
print(f"  wrap: f091->f001 corr={consec[90][0]:.4f}")
vf = np.array(vs_first)
print(f"vs frame1: mean={vf.mean():.4f} min={vf.min():.4f} "
      f"(argmin f{int(vf.argmin())+1:03d})")
