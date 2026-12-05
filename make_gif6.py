#!/usr/bin/env python3
"""Round 6 encoder: frames are generated at 832x1216; delivery downscales
to 704 wide (HQ) / 512 wide (lite) so the r4 watercolor softness is
squeezed by the downscale. Palette/dither follow the round-3 winning
settings (stats_mode=full, bayer scale 3). MP4 twin at 704 wide, crf17.
Usage: make_gif6.py <frame_glob> <out_prefix> [fps]
  -> <out_prefix>.gif, <out_prefix>-lite.gif, <out_prefix>.mp4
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

tmp = tempfile.mkdtemp(prefix="gifr6_")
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
    run([FFMPEG, "-y", "-framerate", fps, "-i", seq,
         "-vf", scale_vf + ",palettegen=stats_mode=full:max_colors=256", pal])
    run([FFMPEG, "-y", "-framerate", fps, "-i", seq, "-i", pal,
         "-lavfi", f"{scale_vf} [x]; [x][1:v] paletteuse=dither={DITHER}:diff_mode=rectangle",
         "-loop", "0", out])
    print(tag, out, os.path.getsize(out), "bytes")


encode_gif("scale=704:-2:flags=lanczos", out_prefix + ".gif", "HQ")
encode_gif("scale=512:-2:flags=lanczos", out_prefix + "-lite.gif", "LITE")

mp4 = out_prefix + ".mp4"
run([FFMPEG, "-y", "-framerate", fps, "-i", seq,
     "-vf", "scale=704:-2:flags=lanczos",
     "-c:v", "libx264", "-crf", "17", "-preset", "slow",
     "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4])
print("MP4", mp4, os.path.getsize(mp4), "bytes")

shutil.rmtree(tmp, ignore_errors=True)
print("ENCODE_DONE")
