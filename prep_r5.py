#!/usr/bin/env python3
"""Round 5 prep: build the inpaint base + mask from P1 at 832x1216.

Base = haru-open-best-p1.png resized to 832x1216 (same aspect as the
1248x1824 original, so a plain resize, no crop).
Mask (white = redraw) covers ONLY:
  - the groin, and
  - the path her LEFT hand travels: from behind the viewer's-right hip,
    across the inner edge of the viewer's-right thigh, to the groin.
Everything else (face, torso, other arm/hand, background) stays pixel-
identical P1 in every keyframe, because each inpaint result is pasted
back onto this base through an eroded, minimally feathered copy of the
mask (kf_batch_r5.py does the paste-back).
Run ON Studio with the ComfyUI venv python.
"""
import os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

W, H = 832, 1216
SRC = os.path.expanduser("~/ComfyUI/input/haru_p1_src.png")
OUTDIR = os.path.expanduser("~/ComfyUI/r5_work")
os.makedirs(OUTDIR, exist_ok=True)

base = Image.open(SRC).convert("RGB").resize((W, H), Image.LANCZOS)
base.save(os.path.join(OUTDIR, "r5_base.png"))
base.save(os.path.expanduser("~/ComfyUI/input/r5_base.png"))

# polygon in 832x1216 coords, traced on P1:
# groin centre ~(416,741); clitoris ~(416,686); labia x 380-452, y 683-803;
# her left arm vanishes behind the viewer's-right hip around (585,637);
# inner edge of viewer's-right thigh runs (455,715) -> (748,611).
POLY = [(352, 636), (468, 622), (545, 600), (600, 610), (615, 665),
        (600, 745), (545, 815), (430, 820), (355, 785), (328, 712)]

mask_img = Image.new("L", (W, H), 0)
d = ImageDraw.Draw(mask_img)
d.polygon(POLY, fill=255)
# extra ellipse snug on the groin itself
d.ellipse([368, 648, 468, 822], fill=255)
mask_img.save(os.path.join(OUTDIR, "r5_mask.png"))
mask_img.save(os.path.expanduser("~/ComfyUI/input/r5_mask.png"))

m = np.asarray(mask_img) > 127
print(f"mask coverage {100 * m.mean():.1f}%")

# overlay preview for visual check
ov = np.asarray(base).astype(np.float32)
red = np.zeros_like(ov); red[..., 0] = 255
ov = np.where(m[..., None], ov * 0.45 + red * 0.55, ov)
Image.fromarray(ov.astype(np.uint8)).save(os.path.join(OUTDIR, "r5_mask_overlay.png"))
print("PREP_DONE", OUTDIR)
