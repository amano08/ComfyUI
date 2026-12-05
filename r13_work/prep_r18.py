#!/usr/bin/env python3
"""Round 18 prep: NEW arm-path mask from P1 at 832x1216.

Round 17 verdict: the ghost/translucency lives in the ANCHORS
themselves -- the forearm crosses the lower belly, skin on skin with
no outline or shadow separation, so inpaint renders it pale no matter
how many candidates are drawn (r16 mass selection could not fix it).

Round 18 redesigns the arm PATH and lets the mask enforce it:
  shoulder -> upper arm down the torso's side, in front of the dark
  hair mass -> elbow LOW beside the hip -> forearm diagonally down
  along the bed-sheet drape / shadow side of the thigh -> wrist below
  the groin -> hand reaching UP from below-front.
The old belly band (r13 parts 4+5) is REMOVED from the mask: the
belly strip is pixel-fixed base now, so the model structurally
cannot draw the forearm across the belly at all.
Face / torso / background stay pixel-identical via the same
paste-back as r13-r17. The groin polygon/ellipse (chain end) is kept
verbatim from r13. Run ON Studio with the ComfyUI venv python.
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
# base is unchanged vs r13 (r13_base.png already exists); just verify size
assert base.size == (W, H)

mask_img = Image.new("L", (W, H), 0)
d = ImageDraw.Draw(mask_img)

# 1) shoulder joint blob (her left shoulder, viewer's right ~(518,320)) -- same as r13
d.ellipse([518 - 74, 320 - 66, 518 + 74, 320 + 66], fill=255)
# 2) upper-arm corridor beside the torso's right edge, over the hair
#    mass, extended lower than r13 so it reaches the low elbow
d.polygon([(578, 292), (656, 320), (670, 470), (664, 610),
           (646, 706), (584, 668), (566, 470), (566, 352)], fill=255)
# 3) elbow blob LOW beside the hip (640,690) -- r13's elbow was (612,622)
d.ellipse([640 - 74, 690 - 68, 640 + 74, 690 + 68], fill=255)
# 4) forearm band: elbow (640,690) -> wrist (480,838), diagonally down
#    across the sheet drape / thigh shadow side. NO belly crossing.
d.polygon([(601, 648), (441, 796), (519, 880), (679, 732)], fill=255)
# 5) weld ellipse over the forearm midpoint (560,764)
d.ellipse([560 - 100, 764 - 62, 560 + 100, 764 + 62], fill=255)
# 6) hand-rise ellipse: the hand occupies wrist->groin (fingers reach up)
d.ellipse([482 - 85, 796 - 75, 482 + 85, 796 + 75], fill=255)
# 7) round-13 groin polygon + groin ellipse (chain end, verbatim)
d.polygon([(352, 636), (468, 622), (545, 600), (600, 610), (615, 665),
           (600, 745), (545, 815), (430, 820), (355, 785), (328, 712)], fill=255)
d.ellipse([368, 648, 468, 822], fill=255)

mask_img.save(os.path.join(OUTDIR, "r18_mask.png"))
mask_img.save(os.path.expanduser("~/ComfyUI/input/r18_mask.png"))

m = np.asarray(mask_img) > 127
lab, n = ndimage.label(m)
sizes = ndimage.sum(m, lab, range(1, n + 1)) if n else []
print(f"mask coverage {100 * m.mean():.1f}%  components {n}  sizes {sorted([int(s) for s in sizes], reverse=True)[:4]}")
assert n == 1, "mask must be ONE connected region"

ov = np.asarray(base).astype(np.float32)
red = np.zeros_like(ov); red[..., 0] = 255
ov = np.where(m[..., None], ov * 0.45 + red * 0.55, ov)
Image.fromarray(ov.astype(np.uint8)).save(os.path.join(OUTDIR, "r18_mask_overlay.png"))
print("PREP18_DONE", OUTDIR)
