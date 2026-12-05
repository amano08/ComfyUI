#!/usr/bin/env python3
"""Round 11 audit sheets: face & hand crops for all 91 r10 frames + anchor details."""
import os
from PIL import Image, ImageDraw

SRC = os.path.expanduser("~/ComfyUI/r10_bgfixed")
OUT = os.path.expanduser("~/ComfyUI/r11_audit")
os.makedirs(OUT, exist_ok=True)

FACE = (215, 55, 505, 335)    # 290x280 at 704x1024
HAND = (225, 455, 495, 730)   # 270x275

def sheet(kind, box, frames, cols, cell):
    cw, ch = cell
    rows = (len(frames) + cols - 1) // cols
    sh = Image.new("RGB", (cols * cw, rows * (ch + 16)), (24, 24, 24))
    d = ImageDraw.Draw(sh)
    for i, n in enumerate(frames):
        im = Image.open(os.path.join(SRC, f"f{n:04d}.png")).convert("RGB")
        crop = im.crop(box).resize((cw, ch), Image.LANCZOS)
        x, y = (i % cols) * cw, (i // cols) * (ch + 16)
        sh.paste(crop, (x, y + 16))
        d.text((x + 4, y + 3), f"f{n:03d}", fill=(255, 255, 80))
    return sh

frames = list(range(1, 92))
for part, fr in enumerate((frames[:31], frames[31:62], frames[62:])):
    sheet("face", FACE, fr, 6, (290, 280)).save(os.path.join(OUT, f"face_sheet{part+1}.png"))
    sheet("hand", HAND, fr, 6, (270, 275)).save(os.path.join(OUT, f"hand_sheet{part+1}.png"))
    print("sheet part", part + 1, "done", flush=True)

# anchor detail crops from 832 masters
S = 832 / 704.0
FACE8 = tuple(int(v * S) for v in FACE)
HAND8 = tuple(int(v * S) for v in HAND)
anchors = {"guriR_a": "adopt_guriR_a.png", "outR": "adopt_outR.png",
           "mid_b": "adopt_mid_b.png", "deep_b": "adopt_deep_b.png",
           "kupaa_c": "adopt_kupaa_c.png", "guriR_b": "adopt_guriR_b.png"}
W8 = os.path.expanduser("~/ComfyUI/r10_work")
for name, fn in anchors.items():
    im = Image.open(os.path.join(W8, fn)).convert("RGB")
    fc = im.crop(FACE8); hc = im.crop(HAND8)
    combo = Image.new("RGB", (fc.width + hc.width + 8, max(fc.height, hc.height)), (24, 24, 24))
    combo.paste(fc, (0, 0)); combo.paste(hc, (fc.width + 8, 0))
    combo.save(os.path.join(OUT, f"anchor_{name}.png"))
    print("anchor", name, "done", flush=True)
print("SHEETS_DONE")
