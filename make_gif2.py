#!/usr/bin/env python3
"""Round 2 GIF encoder: ffmpeg 2-pass palettegen/paletteuse (quality first).
Usage: make_gif2.py <frame_glob> <out_hq.gif> [out_lite.gif] [fps]
Frames are copied to a temp dir as f%04d.png in sorted order.
HQ: native size. Lite: 512w wide. Falls back to PIL if ffmpeg is missing.
"""
import glob, os, shutil, subprocess, sys, tempfile

pattern = sys.argv[1]
out_hq = sys.argv[2]
out_lite = sys.argv[3] if len(sys.argv) > 3 else None
fps = sys.argv[4] if len(sys.argv) > 4 else "16"

frames = sorted(glob.glob(pattern))
if not frames:
    print("NO_FRAMES", pattern)
    sys.exit(2)
print(f"{len(frames)} frames, fps={fps}")

tmp = tempfile.mkdtemp(prefix="gifr2_")
for i, f in enumerate(frames, 1):
    shutil.copy(f, os.path.join(tmp, f"f{i:04d}.png"))
seq = os.path.join(tmp, "f%04d.png")


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-1500:])
        raise SystemExit(f"ffmpeg failed rc={r.returncode}")


def encode(scale_vf, out, tag):
    pal = os.path.join(tmp, f"pal_{tag}.png")
    pre = f"{scale_vf}," if scale_vf else ""
    run(["ffmpeg", "-y", "-framerate", fps, "-i", seq,
         "-vf", pre + "palettegen=stats_mode=diff:max_colors=256", pal])
    lav = (f"{scale_vf} [x]; [x][1:v] paletteuse=dither=sierra2_4a:diff_mode=rectangle"
           if scale_vf else
           "[0:v][1:v] paletteuse=dither=sierra2_4a:diff_mode=rectangle")
    run(["ffmpeg", "-y", "-framerate", fps, "-i", seq, "-i", pal,
         "-lavfi", lav, "-loop", "0", out])
    print(tag, out, os.path.getsize(out), "bytes")


if shutil.which("ffmpeg"):
    encode("", out_hq, "HQ")
    if out_lite:
        encode("scale=512:-2:flags=lanczos", out_lite, "LITE")
else:
    print("ffmpeg not found, PIL fallback")
    from PIL import Image
    dur = round(1000 / float(fps))
    imgs = [Image.open(f).convert("RGB") for f in frames]
    pal_src = imgs[len(imgs) // 2].quantize(colors=256, method=Image.MEDIANCUT)
    q = [im.quantize(palette=pal_src, dither=Image.FLOYDSTEINBERG) for im in imgs]
    q[0].save(out_hq, save_all=True, append_images=q[1:], duration=dur,
              loop=0, optimize=True)
    print("HQ", out_hq, os.path.getsize(out_hq), "bytes")
    if out_lite:
        small = [im.resize((512, round(im.height * 512 / im.width)), Image.LANCZOS)
                 for im in imgs]
        pal2 = small[len(small) // 2].quantize(colors=256, method=Image.MEDIANCUT)
        q2 = [im.quantize(palette=pal2, dither=Image.FLOYDSTEINBERG) for im in small]
        q2[0].save(out_lite, save_all=True, append_images=q2[1:], duration=dur,
                   loop=0, optimize=True)
        print("LITE", out_lite, os.path.getsize(out_lite), "bytes")

shutil.rmtree(tmp, ignore_errors=True)
print("GIF_DONE")
