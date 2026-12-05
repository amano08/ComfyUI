#!/usr/bin/env python3
"""Round 11 audit sheets: face & hand crops for all 91 r10 frames + anchor details."""
import os
from PIL import Image, ImageDraw

SRC = os.path.expanduser("~/ComfyUI/r11_bgfixed")
OUT = os.path.expanduser("~/ComfyUI/r11_audit_final")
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

