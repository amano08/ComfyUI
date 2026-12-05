#!/usr/bin/env python3
"""Round 3 encoder: GIF HQ + GIF lite + MP4 from one frame sequence.
Anti-grain changes vs round 2:
  - palettegen stats_mode=full (palette allocated across ALL frames,
    better skin-gradient coverage than diff mode)
  - paletteuse dither selectable via env DITHER (default bayer:bayer_scale=3;
    ordered dithering reads as fine pattern instead of sierra speckle)
MP4 (x264 crf17) carries the un-quantised quality for judging.
Usage: make_gif3.py <frame_glob> <out_prefix> [fps]
  -> <out_prefix>.gif (704w), <out_prefix>-lite.gif (512w), <out_prefix>.mp4
"""
import glob, os, shutil, subprocess, sys, tempfile

FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
pattern = sys.argv[1]
out_prefix = sys.argv[2]
fps = sys.argv[3] if len(sys.argv) > 3 else "15"
DITHER = os.environ.get("DITHER", "bayer:bayer_scale=3")

frames = sorted(glob.glob(pattern))
if not frames:
    print("NO_FRAMES", pattern); sys.exit(2)
print(f"{len(frames)} frames, fps={fps}, dither={DITHER}")

tmp = tempfile.mkdtemp(prefix="gifr3_")
for i, f in enumerate(frames, 1):
    shutil.copy(f, os.path.join(tmp, f"f{i:04d}.png"))
seq = os.path.join(tmp, "f%04d.png")


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-1500:])
        raise SystemExit(f"ffmpeg failed rc={r.returncode}")


def encode_gif(scale_vf, out, tag):
    pal = os.path.join(tmp, f"pal_{tag}.png")
    pre = f"{scale_vf}," if scale_vf else ""
    run([FFMPEG, "-y", "-framerate", fps, "-i", seq,
         "-vf", pre + "palettegen=stats_mode=full:max_colors=256", pal])
    lav = (f"{scale_vf} [x]; [x][1:v] paletteuse=dither={DITHER}:diff_mode=rectangle"
           if scale_vf else
           f"[0:v][1:v] paletteuse=dither={DITHER}:diff_mode=rectangle")
    run([FFMPEG, "-y", "-framerate", fps, "-i", seq, "-i", pal,
         "-lavfi", lav, "-loop", "0", out])
    print(tag, out, os.path.getsize(out), "bytes")


encode_gif("", out_prefix + ".gif", "HQ")
encode_gif("scale=512:-2:flags=lanczos", out_prefix + "-lite.gif", "LITE")

mp4 = out_prefix + ".mp4"
run([FFMPEG, "-y", "-framerate", fps, "-i", seq,
     "-c:v", "libx264", "-crf", "17", "-preset", "slow",
     "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4])
print("MP4", mp4, os.path.getsize(mp4), "bytes")

shutil.rmtree(tmp, ignore_errors=True)
print("ENCODE_DONE")
