#!/usr/bin/env python3
"""Round 18 poses: OpenPose BODY_18 skeletons matching the P1 base
composition, one per act phase, with the REDESIGNED arm path.

The rest of the body matches P1's actual pose (sitting on the bed
edge, legs spread) so ControlNet does not fight the pixel-fixed base.
Only her left arm (viewer's right) follows the new route:
  shoulder (518,320) -> elbow LOW beside the hip (640,690) ->
  wrist below the groin (phase-dependent, ~(466-494, 800-852)),
  hand reaching up from below-front. The forearm lies along the
  bed-sheet drape / thigh shadow side, never across the belly.
Her right arm (viewer's left) hangs beside the torso as in P1
(it is outside the mask; approximate is fine).

Output: ~/ComfyUI/input/r18poses/pose_<phase>.png + sheet.png QA.
Run ON Studio with the ComfyUI venv python.
"""
import os
from PIL import Image, ImageDraw

W, H = 832, 1216
OUT = os.path.expanduser("~/ComfyUI/input/r18poses")
os.makedirs(OUT, exist_ok=True)

PAIRS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9),
         (9, 10), (1, 11), (11, 12), (12, 13), (1, 0), (0, 14), (14, 16),
         (0, 15), (15, 17)]
PAIR_COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0),
               (170, 255, 0), (85, 255, 0), (0, 255, 0), (0, 255, 85),
               (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255),
               (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255),
               (255, 0, 170)]
JOINT_COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0),
                (170, 255, 0), (85, 255, 0), (0, 255, 0), (0, 255, 85),
                (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255),
                (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255),
                (255, 0, 170), (255, 0, 85)]

# BODY_18 order: nose, neck, Rsh, Relb, Rwri, Lsh, Lelb, Lwri,
#                Rhip, Rknee, Rank, Lhip, Lknee, Lank, Reye, Leye, Rear, Lear
# (R/L are the PERSON's; her right = viewer's left.)
FIXED = {
    0: (416, 288),    # nose
    1: (416, 335),    # neck
    2: (312, 348),    # R shoulder
    3: (252, 575),    # R elbow (arm hangs beside torso, as in P1)
    4: (292, 795),    # R wrist (hand near sheet beside thigh, hidden-ish)
    5: (518, 320),    # L shoulder (acting arm)
    6: (640, 690),    # L elbow LOW beside the hip -- the redesign
    8: (302, 700),    # R hip
    9: (98, 700),     # R knee
    10: (152, 1132),  # R ankle
    11: (528, 696),   # L hip
    12: (712, 688),   # L knee
    13: (608, 1118),  # L ankle
    14: (400, 278),   # R eye
    15: (432, 278),   # L eye
    16: (382, 288),   # R ear
    17: (450, 288),   # L ear
}
# L wrist (joint 7) per phase: below the groin, hand reaching up.
WRISTS = {
    "guri":  (466, 800),   # fingertips up at the clitoris
    "deep":  (480, 830),
    "out":   (464, 840),
    "kupaa": (494, 844),   # slightly wider/lower for the two-side hook
    "mid":   (478, 830),
}


def render(wrist):
    kps = [None] * 18
    for j, p in FIXED.items():
        kps[j] = p
    kps[7] = wrist
    img = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(img)
    for (a, b), c in zip(PAIRS, PAIR_COLORS):
        d.line([kps[a], kps[b]], fill=c, width=7)
    for j, p in enumerate(kps):
        r = 6
        d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=JOINT_COLORS[j])
    return img


sheet = Image.new("RGB", (208 * 5, 304), (20, 20, 20))
for i, (phase, wrist) in enumerate(WRISTS.items()):
    im = render(wrist)
    im.save(os.path.join(OUT, f"pose_{phase}.png"))
    sheet.paste(im.resize((208, 304)), (i * 208, 0))
    print(phase, "wrist", wrist)
sheet.save(os.path.join(OUT, "sheet.png"))
print("POSES18_DONE", OUT)
