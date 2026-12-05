#!/usr/bin/env python3
"""Round 5 inspection sheet: key frames + seam/groin crops from bgfixed frames."""
import os, sys
from PIL import Image

D = os.path.expanduser("~/ComfyUI/r5_frames")
OUT = os.path.expanduser("~/ComfyUI/r5_work")
picks = [1, 13, 25, 43, 61, 91]
thumbs = []
for n in picks:
    im = Image.open(os.path.join(D, f"f{n:04d}.png")).convert("RGB")
    thumbs.append(im.resize((352, 512), Image.LANCZOS))
sheet = Image.new("RGB", (352 * 3, 512 * 2), "white")
for i, t in enumerate(thumbs):
    sheet.paste(t, ((i % 3) * 352, (i // 3) * 512))
sheet.save(os.path.join(OUT, "sheet_r5.png"))

f43 = Image.open(os.path.join(D, "f0043.png")).convert("RGB")
f43.crop((230, 480, 480, 730)).resize((500, 500), Image.LANCZOS).save(os.path.join(OUT, "crop_groin_r5.png"))
f43.crop((230, 30, 480, 280)).resize((500, 500), Image.LANCZOS).save(os.path.join(OUT, "crop_face_r5.png"))
f13 = Image.open(os.path.join(D, "f0013.png")).convert("RGB")
f13.crop((430, 380, 704, 654)).resize((548, 548), Image.LANCZOS).save(os.path.join(OUT, "crop_hip_r5.png"))
print("SHEET_DONE")
