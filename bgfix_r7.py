#!/usr/bin/env python3
"""Round 7 background fixation — round 5 seam, union mask.

Same seam treatment that round 5 proved halo-free (dilate 5 / erode 3,
sigma 1.2 feather, band colour matching capped at +-6, clip before
uint8). ONE change vs bgfix_r5.py: in round 7 the character actually
moves (torso sway, forearm across the thigh), so a mask segmented from
the source still alone could clip moved body parts and freeze them
mid-pose. The character mask is therefore the UNION of the HSV
segmentations of the source still AND every selected keyframe (all at
delivery size 704x1024). Background pixels still come from the source
still only; hard background (mask < 0.001) stays bit-identical to it.

Usage: bgfix_r7.py <interp_glob> <source_png> <out_dir> <keyframe_glob>
Run ON Studio with the ComfyUI venv python.
"""
import glob, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage

W, H = 704, 1024
pattern, src_path, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
kf_pattern = sys.argv[4] if len(sys.argv) > 4 else ""
os.makedirs(out_dir, exist_ok=True)

frames = sorted(glob.glob(pattern))
if not frames:
    print("NO_FRAMES", pattern); sys.exit(2)
print(f"{len(frames)} generated frames")

def scale_cover(im):
    sw, sh = im.size
    scale = max(W / sw, H / sh)
    nw, nh = round(sw * scale), round(sh * scale)
    rs = im.resize((nw, nh), Image.LANCZOS)
    left, top = (nw - W) // 2, (nh - H) // 2
    return rs.crop((left, top, left + W, top + H))

def segment(rgb_np):
    rgb = rgb_np / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(axis=2); mn = rgb.min(axis=2); diff = mx - mn
    sat = np.where(mx > 0, diff / np.maximum(mx, 1e-6), 0)
    hue = np.zeros_like(mx)
    m = diff > 1e-6
    mr = m & (mx == r); mg = m & (mx == g); mb = m & (mx == b)
    hue[mr] = ((g - b)[mr] / diff[mr]) % 6
    hue[mg] = (b - r)[mg] / diff[mg] + 2
    hue[mb] = (r - g)[mb] / diff[mb] + 4
    hue /= 6.0
    skin = (hue > 0.012) & (hue < 0.115) & (sat > 0.11) & (sat < 0.72) & (mx > 0.42)
    pink = (((hue > 0.90) | (hue < 0.012)) & (sat > 0.16) & (mx > 0.28))
    hair = (mx < 0.30) & (sat < 0.60)
    mask = skin | pink | hair
    mask = ndimage.binary_closing(mask, structure=np.ones((5, 5)), iterations=2)
    lab, n = ndimage.label(mask)
    if n:
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        keep = np.zeros_like(mask)
        for i, s in enumerate(sizes, 1):
            if s >= 300:
                keep |= lab == i
        mask = keep
    return ndimage.binary_fill_holes(mask)

src = scale_cover(Image.open(src_path).convert("RGB"))
src_np = np.asarray(src).astype(np.float32)
src.save(os.path.join(out_dir, "_source_scaled.png"))

mask = segment(src_np)
kf_files = sorted(glob.glob(kf_pattern)) if kf_pattern else []
for kf in kf_files:
    km = segment(np.asarray(scale_cover(Image.open(kf).convert("RGB"))).astype(np.float32))
    mask |= km
print(f"union mask from source + {len(kf_files)} keyframes")

yy, xx = np.mgrid[0:H, 0:W]
ellipse = ((xx - 352) / 205.0) ** 2 + ((yy - 645) / 140.0) ** 2 <= 1.0
mask |= ellipse
# R5 seam: dilate 5, erode 3 (seam ~2px outside the silhouette)
mask = ndimage.binary_dilation(mask, iterations=5)
mask = ndimage.binary_erosion(mask, iterations=3)
mask_f = ndimage.gaussian_filter(mask.astype(np.float32), sigma=1.2)
mask_f = np.clip(mask_f, 0, 1)

Image.fromarray((mask_f * 255).astype(np.uint8)).save(os.path.join(out_dir, "_mask.png"))
overlay = (src_np * 0.55 + np.stack([mask_f * 255] * 3, axis=2) * 0.45).astype(np.uint8)
Image.fromarray(overlay).save(os.path.join(out_dir, "_mask_overlay.png"))
hard_bg = mask_f < 0.001
band = (mask_f > 0.03) & (mask_f < 0.97)
print(f"mask coverage {100 * (mask_f > 0.5).mean():.1f}%  hard-bg {100 * hard_bg.mean():.1f}%  band {band.sum()}px")

gen0 = np.asarray(Image.open(frames[0]).convert("RGB")).astype(np.float32)
prev, motion = gen0, []
out_frames = []
for i, f in enumerate(frames):
    gen = np.asarray(Image.open(f).convert("RGB")).astype(np.float32)
    if i > 0 and hard_bg.any():
        motion.append(np.abs(gen - prev)[hard_bg].mean())
    prev = gen
    if band.any():
        off = (gen - src_np)[band].mean(axis=0)
        off = np.clip(off, -6, 6)
        gen = np.clip(gen - off[None, None, :] * mask_f[..., None], 0, 255)
    out = np.clip(gen * mask_f[..., None] + src_np * (1 - mask_f[..., None]), 0, 255)
    out_frames.append(out)
    Image.fromarray(out.astype(np.uint8)).save(os.path.join(out_dir, f"f{i + 1:04d}.png"))

if motion:
    print(f"raw bg motion (mean|diff| in hard-bg, consecutive frames): "
          f"mean {np.mean(motion):.3f}  max {np.max(motion):.3f}")

bad = 0
for i in (0, len(out_frames) // 2, len(out_frames) - 1):
    d = np.abs(out_frames[i] - src_np)[hard_bg].max()
    bad = max(bad, d)
print(f"verify hard-bg max|out-source| on sampled frames: {bad}")
print("BGFIX_DONE", out_dir)
