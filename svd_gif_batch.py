#!/usr/bin/env python3
"""SVD XT img2vid + RIFE x2 interpolation driver for ComfyUI (run ON Studio).

Usage: venv/bin/python svd_gif_batch.py <src_image> <prefix> [seed] [motion_bucket]
Outputs frames via SaveImage into ComfyUI/output (raw 25f + interpolated 49f).
"""
import json, os, sys, time, urllib.request

BASE = "http://127.0.0.1:" + os.environ.get("COMFY_PORT", "8188")
src = sys.argv[1] if len(sys.argv) > 1 else "haru_a2_src.png"
prefix = sys.argv[2] if len(sys.argv) > 2 else "svd_a2"
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261115
motion = int(sys.argv[4]) if len(sys.argv) > 4 else 127
W, H = 576, 1024

wf = {
    "1": {"class_type": "LoadImage", "inputs": {"image": src}},
    "2": {"class_type": "ImageScale", "inputs": {
        "image": ["1", 0], "width": W, "height": H,
        "upscale_method": "lanczos", "crop": "center"}},
    "3": {"class_type": "ImageOnlyCheckpointLoader",
          "inputs": {"ckpt_name": "svd_xt.safetensors"}},
    "5": {"class_type": "SVD_img2vid_Conditioning", "inputs": {
        "clip_vision": ["3", 1], "init_image": ["2", 0], "vae": ["3", 2],
        "width": W, "height": H, "video_frames": 14,
        "motion_bucket_id": motion, "fps": 6, "augmentation_level": 0.02}},
    "6": {"class_type": "KSampler", "inputs": {
        "model": ["3", 0], "positive": ["5", 0], "negative": ["5", 1],
        "latent_image": ["5", 2], "seed": seed, "steps": 20, "cfg": 2.5,
        "sampler_name": "euler", "scheduler": "karras", "denoise": 1.0}},
    "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["3", 2]}},
    "8": {"class_type": "RIFE VFI", "inputs": {
        "frames": ["7", 0], "ckpt_name": "rife49.pth", "multiplier": 2,
        "clear_cache_after_n_frames": 10, "fast_mode": True, "ensemble": True,
        "scale_factor": 1.0, "dtype": "float32", "torch_compile": False,
        "batch_size": 1}},
    "9": {"class_type": "SaveImage", "inputs": {
        "images": ["8", 0], "filename_prefix": prefix + "_interp"}},
    "10": {"class_type": "SaveImage", "inputs": {
        "images": ["7", 0], "filename_prefix": prefix + "_raw"}},
}

def post(path, payload):
    req = urllib.request.Request(BASE + path,
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())

def get(path):
    with urllib.request.urlopen(BASE + path) as r:
        return json.loads(r.read())

t0 = time.time()
res = post("/prompt", {"prompt": wf})
pid = res["prompt_id"]
print(f"queued prompt_id={pid} src={src} seed={seed} motion={motion}", flush=True)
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
        print("outputs:", json.dumps(outs), flush=True)
        if status.get("status_str") != "success":
            print("STATUS_DETAIL:", json.dumps(status)[:2000], flush=True)
            sys.exit(2)
        break
    q = get("/queue")
    running = len(q.get("queue_running", []))
    pending = len(q.get("queue_pending", []))
    print(f"[{el}s] running={running} pending={pending}", flush=True)
    if el > 3600:
        print("TIMEOUT", flush=True)
        sys.exit(3)
