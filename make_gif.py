#!/usr/bin/env python3
"""Assemble a GIF from ComfyUI output frames with a shared global palette.

Usage: make_gif.py <frames_glob_dir> <prefix> <out.gif> [fps] [colors] [width]
Run on Studio with the ComfyUI venv python (Pillow available).
"""
import glob, sys
from PIL import Image

frames_dir = sys.argv[1]
prefix = sys.argv[2]
out = sys.argv[3]
fps = float(sys.argv[4]) if len(sys.argv) > 4 else 7.67
colors = int(sys.argv[5]) if len(sys.argv) > 5 else 256
width = int(sys.argv[6]) if len(sys.argv) > 6 else 0

paths = sorted(glob.glob(f"{frames_dir}/{prefix}_*.png"))
print(f"{len(paths)} frames")
frames = [Image.open(p).convert("RGB") for p in paths]
if width and frames[0].width != width:
    h = int(frames[0].height * width / frames[0].width)
    frames = [f.resize((width, h), Image.LANCZOS) for f in frames]

# Global palette from a vertical montage of sampled frames (better color spread)
sample = frames[:: max(1, len(frames) // 8)][:8]
montage = Image.new("RGB", (sample[0].width, sample[0].height * len(sample)))
for i, f in enumerate(sample):
    montage.paste(f, (0, i * f.height))
pal = montage.quantize(colors=colors, method=Image.MEDIANCUT)
qframes = [f.quantize(colors=colors, palette=pal, dither=Image.FLOYDSTEINBERG)
           for f in frames]

duration_ms = int(round(1000 / fps))
qframes[0].save(out, save_all=True, append_images=qframes[1:],
                duration=duration_ms, loop=0, optimize=True)
import os
print(f"saved {out}: {os.path.getsize(out)/1e6:.1f} MB, "
      f"{len(qframes)} frames x {duration_ms}ms = "
      f"{len(qframes)*duration_ms/1000:.2f}s, size={qframes[0].size}")
