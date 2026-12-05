#!/usr/bin/env python3
"""Round 6: standalone RIFE pass over the final (QA-fixed, face-edited)
24 raw frames. The main driver (ad_gif_batch6.py) interpolates its own
unedited raws; the deliverable instead interpolates AFTER frame fixes
and face edits, so interpolation must be re-run on the edited sequence.

Usage: rife_r6.py <input_dir_of_24_pngs> <prefix>
  input frames must be named f00.png .. f23.png in <input_dir>
  (relative to ~/ComfyUI/input/, e.g. "r6final")
Runs ON Studio against :8189 (COMFY_PORT). Output: <prefix>_interp_*.png
in ~/ComfyUI/output (24 + 23*3 = 93 frames at multiplier 4).
"""
import json, os, sys, time, urllib.request

BASE = "http://127.0.0.1:" + os.environ.get("COMFY_PORT", "8189")
FRAMES = 24
indir = sys.argv[1]
prefix = sys.argv[2]

wf = {}
for i in range(FRAMES):
    wf[str(100 + i)] = {"class_type": "LoadImage",
                        "inputs": {"image": f"{indir}/f{i:02d}.png"}}
prev = ["100", 0]
for i in range(1, FRAMES):
    nid = str(130 + i - 1)
    wf[nid] = {"class_type": "ImageBatch",
               "inputs": {"image1": prev, "image2": [str(100 + i), 0]}}
    prev = [nid, 0]
wf["200"] = {"class_type": "RIFE VFI", "inputs": {
    "frames": prev, "ckpt_name": "rife49.pth", "multiplier": 4,
    "clear_cache_after_n_frames": 10, "fast_mode": True, "ensemble": True,
    "scale_factor": 1.0, "dtype": "float32", "torch_compile": False,
    "batch_size": 1}}
wf["201"] = {"class_type": "SaveImage", "inputs": {
    "images": ["200", 0], "filename_prefix": prefix + "_interp"}}


def post(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def get(path):
    with urllib.request.urlopen(BASE + path) as r:
        return json.loads(r.read())


t0 = time.time()
res = post("/prompt", {"prompt": wf})
if "error" in res:
    print("PROMPT_ERROR:", json.dumps(res)[:1500], flush=True)
    sys.exit(4)
pid = res["prompt_id"]
print(f"queued rife pid={pid}", flush=True)
while True:
    time.sleep(15)
    hist = get(f"/history/{pid}")
    el = int(time.time() - t0)
    if pid in hist:
        entry = hist[pid]
        status = entry.get("status", {})
        print(f"done in {el}s status={status.get('status_str')}", flush=True)
        outs = []
        for node_out in entry.get("outputs", {}).values():
            for img in node_out.get("images", []):
                outs.append(img["filename"])
        print("outputs:", len(outs), "files", flush=True)
        if status.get("status_str") != "success":
            print("STATUS_DETAIL:", json.dumps(status)[:2000], flush=True)
            sys.exit(2)
        break
    if el > 2400:
        print("TIMEOUT", flush=True)
        sys.exit(3)
print(f"TOTAL {int(time.time()-t0)}s", flush=True)
