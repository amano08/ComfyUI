#!/usr/bin/env python3
"""Round 13 prep: base + LARGE arm-chain mask from P1 at 832x1216.

Round 5's mask (4.9%) covered only the groin + hand path, so the arm
itself stayed pixel-frozen and the hand emerged from the belly fold.
Round 13 redraws ONE connected region containing the whole kinetic
chain of her acting (left, viewer's-right) arm:
  shoulder joint -> upper arm beside the torso -> elbow ->
  forearm across the lower belly -> hand -> groin contact zone
(the round-5 groin polygon/ellipse is kept as the chain's end).
Everything outside stays pixel-identical P1 via paste-back
(kf_batch_r13.py) and the final composite (fix_r13.py).
Run ON Studio with the ComfyUI venv python.
"""
import os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

W, H = 832, 1216
SRC = os.path.expanduser("~/ComfyUI/input/haru_p1_src.png")
OUTDIR = os.path.expanduser("~/ComfyUI/r13_work")
os.makedirs(OUTDIR, exist_ok=True)

base = Image.open(SRC).convert("RGB").resize((W, H), Image.LANCZOS)
base.save(os.path.join(OUTDIR, "r13_base.png"))
base.save(os.path.expanduser("~/ComfyUI/input/r13_base.png"))

mask_img = Image.new("L", (W, H), 0)
d = ImageDraw.Draw(mask_img)

# 1) shoulder joint blob (her left shoulder, viewer's right ~(518,320);
#    trimmed so it hugs the joint and stays off the wall / breast)
d.ellipse([518 - 74, 320 - 66, 518 + 74, 320 + 66], fill=255)
# 2) upper-arm corridor beside the torso's right edge (over hair/side)
d.polygon([(580, 295), (655, 325), (668, 470), (652, 600),
           (600, 658), (556, 600), (570, 450), (568, 355)], fill=255)
# 3) elbow blob
d.ellipse([612 - 72, 622 - 66, 612 + 72, 622 + 66], fill=255)
# 4) forearm band across the lower belly: elbow (615,620) -> wrist (445,715)
d.polygon([(582, 561), (648, 679), (478, 774), (412, 656)], fill=255)
# 5) weld ellipse over the forearm resting zone / lower belly
d.ellipse([500 - 95, 665 - 60, 500 + 95, 665 + 60], fill=255)
# 6) round-5 groin polygon + groin ellipse (chain end, traced on P1)
d.polygon([(352, 636), (468, 622), (545, 600), (600, 610), (615, 665),
           (600, 745), (545, 815), (430, 820), (355, 785), (328, 712)], fill=255)
d.ellipse([368, 648, 468, 822], fill=255)

mask_img.save(os.path.join(OUTDIR, "r13_mask.png"))
mask_img.save(os.path.expanduser("~/ComfyUI/input/r13_mask.png"))

m = np.asarray(mask_img) > 127
lab, n = ndimage.label(m)
sizes = ndimage.sum(m, lab, range(1, n + 1)) if n else []
print(f"mask coverage {100 * m.mean():.1f}%  components {n}  sizes {sorted([int(s) for s in sizes], reverse=True)[:4]}")

ov = np.asarray(base).astype(np.float32)
red = np.zeros_like(ov); red[..., 0] = 255
ov = np.where(m[..., None], ov * 0.45 + red * 0.55, ov)
Image.fromarray(ov.astype(np.uint8)).save(os.path.join(OUTDIR, "r13_mask_overlay.png"))
print("PREP_DONE", OUTDIR)
