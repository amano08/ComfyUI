#!/usr/bin/env python3
"""Round 4 encoder: GIF HQ + GIF lite (ffmpeg 2-pass palette, as round 2)
plus an MP4 twin (libx264) so the non-GIF quality can be judged too.
Usage: make_gif4.py <frame_glob> <out_base> [fps]
Writes <out_base>.gif, <out_base>-lite.gif, <out_base>.mp4.
"""
import glob, os, shutil, subprocess, sys, tempfile

pattern = sys.argv[1]
out_base = sys.argv[2]
fps = sys.argv[3] if len(sys.argv) > 3 else "15"

frames = sorted(glob.glob(pattern))
if not frames:
    print("NO_FRAMES", pattern)
    sys.exit(2)
print(f"{len(frames)} frames, fps={fps}")

tmp = tempfile.mkdtemp(prefix="gifr4_")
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


encode("", out_base + ".gif", "HQ")
encode("scale=512:-2:flags=lanczos", out_base + "-lite.gif", "LITE")
mp4 = out_base + ".mp4"
run(["ffmpeg", "-y", "-framerate", fps, "-i", seq,
     "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", mp4])
print("MP4", mp4, os.path.getsize(mp4), "bytes")
shutil.rmtree(tmp, ignore_errors=True)
print("ENCODE_DONE")
