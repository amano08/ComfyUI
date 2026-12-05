#!/usr/bin/env python3
"""Round 5 assembly: RIFE-interpolate a 16-anchor keyframe timeline.

Anchors are kf_<name>.png in ~/ComfyUI/r5_work (832x1216). Each is
downscaled to the delivery size 704x1024, batched in order, and run
through RIFE VFI x6 -> 91 frames at 15fps = 6.07s (same skeleton as
rounds 2-4). Anchor 15 must equal anchor 0 for a seamless GIF loop.

Usage: assemble_r5.py <name0> <name1> ... <name15>   (16 names)
Runs ON Studio against the isolated instance :8189.
"""
import json, os, sys, time, urllib.request, uuid
from PIL import Image

API = "http://127.0.0.1:8189"
WORK = os.path.expanduser("~/ComfyUI/r5_work")
INP = os.path.expanduser("~/ComfyUI/input")
W, H = 704, 1024

names = sys.argv[1:]
if len(names) != 16:
    print(f"need exactly 16 anchor names, got {len(names)}"); sys.exit(2)

for i, n in enumerate(names):
    src = os.path.join(WORK, f"kf_{n}.png")
    im = Image.open(src).convert("RGB").resize((W, H), Image.LANCZOS)
    im.save(os.path.join(INP, f"r5_anchor_{i:02d}.png"))
print("anchors written:", ", ".join(names), flush=True)

wf = {"1": {"class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "prefectiousXLNSFW_v10.safetensors"}}}
prev = None
for i in range(16):
    nid = str(20 + i)
    wf[nid] = {"class_type": "LoadImage", "inputs": {"image": f"r5_anchor_{i:02d}.png"}}
    if prev is None:
        prev = nid
    else:
        bid = str(60 + i)
        wf[bid] = {"class_type": "ImageBatch",
                   "inputs": {"image1": [prev, 0], "image2": [nid, 0]}}
        prev = bid
wf["90"] = {"class_type": "RIFE VFI", "inputs": {
    "frames": [prev, 0], "ckpt_name": "rife49.pth", "multiplier": 6,
    "clear_cache_after_n_frames": 10, "fast_mode": True, "ensemble": True,
    "scale_factor": 1.0, "dtype": "float32", "torch_compile": False, "batch_size": 1}}
wf["91"] = {"class_type": "SaveImage", "inputs": {"images": ["90", 0],
            "filename_prefix": "r5_interp"}}

body = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode()
req = urllib.request.Request(API + "/prompt", data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req) as r:
    pid = json.load(r)["prompt_id"]
print("queued", pid, flush=True)
t0 = time.time()
while True:
    time.sleep(10)
    with urllib.request.urlopen(API + "/history/" + pid) as r:
        hist = json.load(r)
    if pid in hist:
        st = hist[pid].get("status", {})
        if st.get("status_str") == "error":
            print("ERROR", st); sys.exit(1)
        n = sum(len(node.get("images", [])) for node in hist[pid].get("outputs", {}).values())
        print(f"ASSEMBLE_DONE {n} frames in {time.time()-t0:.0f}s")
        break
    if time.time() - t0 > 1800:
        print("TIMEOUT"); sys.exit(1)
