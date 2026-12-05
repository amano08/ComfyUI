#!/usr/bin/env python3
"""Round 6: procedural OpenPose (BODY_18) dance-loop sequence, 24 frames, 832x1216.

Same choreography as round 4 (make_poses_r4.py) but sampled at 24 points
instead of 16, so adjacent-pose displacement is ~2/3 of r4 (the r4 failure
mode was pose-to-pose jumps: arms vanishing / hands crushing in the
interpolation). Layout constants are scaled from the 704x1024 originals
by (832/704, 1216/1024). All terms are pure sinusoids over one period ->
frame 23 flows back into frame 0 seamlessly.

Output: pose_00.png .. pose_23.png (black bg, standard OpenPose colors)
+ sheet.png contact sheet for visual QA.
Run with any python3 that has PIL (Studio: ~/ComfyUI/venv/bin/python).
"""
import math, os, sys
from PIL import Image, ImageDraw

W, H = 832, 1216
N = 24
OUT = sys.argv[1] if len(sys.argv) > 1 else "."

SX = W / 704.0
SY = H / 1024.0
SL = (SX + SY) / 2.0

# BODY_18 pairs + canonical OpenPose colors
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

CX = 352.0 * SX           # body center x
HIP_Y = 470.0 * SY
SH_Y = 224.0 * SY
NECK_Y = 206.0 * SY
NOSE_Y = 150.0 * SY
KNEE_Y = 716.0 * SY
ANKLE_Y = 956.0 * SY
SH_HALF = 58.0 * SX       # shoulder half width
HIP_HALF = 44.0 * SX
UP, FO = 92.0 * SL, 84.0 * SL  # upper-arm / forearm lengths


def arm(sx, sy, ang, bend, side):
    """side=-1: person's right (image left); +1: left (image right).
    ang: angle of upper arm from straight-down, rotating outward.
    bend: extra rotation of forearm in the same rotational sense."""
    ex = sx + UP * math.sin(ang) * side
    ey = sy - UP * math.cos(ang)
    a2 = ang + bend
    wx = ex + FO * math.sin(a2) * side
    wy = ey - FO * math.cos(a2)
    return (ex, ey), (wx, wy)


def frame_kps(i):
    t = 2 * math.pi * i / N
    sway = math.sin(t)
    bob = math.sin(2 * t)
    hip_cx = CX + 24 * SX * sway
    hip_y = HIP_Y + 7 * SY * bob
    sh_cx = CX + 13 * SX * math.sin(t - 0.7)
    sh_y = SH_Y + 5 * SY * math.sin(2 * t + 0.4)
    tilt = 4.5 * SY * sway  # pelvic tilt (px)
    r_hip = (hip_cx - HIP_HALF, hip_y + tilt)
    l_hip = (hip_cx + HIP_HALF, hip_y - tilt)
    r_sh = (sh_cx - SH_HALF, sh_y - 2.0 * SY * math.sin(t - 0.7))
    l_sh = (sh_cx + SH_HALF, sh_y + 2.0 * SY * math.sin(t - 0.7))
    neck = (sh_cx, NECK_Y + 5 * SY * math.sin(2 * t + 0.4))
    lean = 10 * SX * math.sin(t - 0.7)
    nose = (neck[0] + lean, NOSE_Y + 4 * SY * math.sin(2 * t + 0.4))
    r_eye = (nose[0] - 11 * SX, nose[1] - 7 * SY)
    l_eye = (nose[0] + 11 * SX, nose[1] - 7 * SY)
    r_ear = (nose[0] - 18 * SX, nose[1] + 1 * SY)
    l_ear = (nose[0] + 18 * SX, nose[1] + 1 * SY)
    # legs: knees track hips with slight outward bow; ankles planted near base
    r_knee = (r_hip[0] - 3 * SX + 5 * SX * sway, KNEE_Y + 6 * SY * bob + 4 * SY)
    l_knee = (l_hip[0] + 3 * SX + 5 * SX * sway, KNEE_Y + 6 * SY * bob + 4 * SY)
    heel_r = 8 * SY * max(0.0, math.sin(t))
    heel_l = 8 * SY * max(0.0, -math.sin(t))
    r_ank = (CX - 54 * SX + 8 * SX * sway, ANKLE_Y - heel_r)
    l_ank = (CX + 54 * SX + 8 * SX * sway, ANKLE_Y - heel_l)
    # arms: right raised & waving; left swinging low, counter-phase (same as r4)
    a_r = 2.30 + 0.30 * math.sin(t + 0.9)
    b_r = 0.55 + 0.35 * math.sin(t + 1.7)
    r_elb, r_wri = arm(r_sh[0], r_sh[1], a_r, b_r, -1)
    a_l = 0.80 + 0.38 * math.sin(t + math.pi)
    b_l = 0.60 + 0.30 * math.sin(t + 2.2)
    l_elb, l_wri = arm(l_sh[0], l_sh[1], a_l, b_l, +1)
    # order: nose, neck, Rsh, Relb, Rwri, Lsh, Lelb, Lwri,
    #        Rhip, Rknee, Rank, Lhip, Lknee, Lank, Reye, Leye, Rear, Lear
    return [nose, neck, r_sh, r_elb, r_wri, l_sh, l_elb, l_wri,
            r_hip, r_knee, r_ank, l_hip, l_knee, l_ank,
            r_eye, l_eye, r_ear, l_ear]


def render(kps):
    img = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(img)
    for (a, b), c in zip(PAIRS, PAIR_COLORS):
        d.line([kps[a], kps[b]], fill=c, width=7)
    for j, p in enumerate(kps):
        r = 6
        d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r],
                  fill=JOINT_COLORS[j])
    return img


os.makedirs(OUT, exist_ok=True)
frames = []
for i in range(N):
    im = render(frame_kps(i))
    im.save(os.path.join(OUT, f"pose_{i:02d}.png"))
    frames.append(im.resize((208, 304)))
sheet = Image.new("RGB", (208 * 8, 304 * 3), (20, 20, 20))
for i, f in enumerate(frames):
    sheet.paste(f, ((i % 8) * 208, (i // 8) * 304))
sheet.save(os.path.join(OUT, "sheet.png"))
# also dump nose keypoints for the face-edit stage
import json
noses = [frame_kps(i)[0] for i in range(N)]
with open(os.path.join(OUT, "noses.json"), "w") as fh:
    json.dump([[round(x, 1), round(y, 1)] for x, y in noses], fh)
print("poses written to", OUT)
