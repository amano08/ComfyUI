#!/usr/bin/env python3
"""AnimateDiff Evolved (SDXL beta motion module) img2vid + RIFE driver.
Run ON Studio against the test ComfyUI instance (COMFY_PORT, default 8189).

img2vid method: VAE-encode the still, RepeatLatentBatch x16, KSampler denoise<1
with the motion-module-injected model. RIFE x3 -> 46 frames (~6s at 8fps GIF).
"""
import json, os, sys, time, urllib.request

BASE = "http://127.0.0.1:" + os.environ.get("COMFY_PORT", "8189")
src = sys.argv[1] if len(sys.argv) > 1 else "haru_a2_src.png"
prefix = sys.argv[2] if len(sys.argv) > 2 else "ad_a2"
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261115
denoise = float(sys.argv[4]) if len(sys.argv) > 4 else 0.85
W, H = 576, 1024

POS = ("masterpiece, best quality, 1girl, solo, young adult woman, black hair, "
       "medium hair, bangs, see-through bangs, brown eyes, fair skin, glossy skin, "
       "detailed eyes, gentle smile, looking at viewer, upper body, indoors, "
       "soft lighting, hair swaying, blinking")
NEG = ("worst quality, low quality, blurry, deformed, bad anatomy, "
       "extra fingers, huge breasts, gigantic breasts")

wf = {
    "1": {"class_type": "CheckpointLoaderSimple",
          "inputs": {"ckpt_name": "prefectiousXLNSFW_v10.safetensors"}},
    "2": {"class_type": "ADE_AnimateDiffLoaderWithContext", "inputs": {
        "model": ["1", 0], "model_name": "mm_sdxl_v10beta_fp16.safetensors",
        "beta_schedule": "linear (AnimateDiff-SDXL)"}},
    "3": {"class_type": "CLIPTextEncode", "inputs": {
        "clip": ["1", 1], "text": POS}},
    "4": {"class_type": "CLIPTextEncode", "inputs": {
        "clip": ["1", 1], "text": NEG}},
    "5": {"class_type": "LoadImage", "inputs": {"image": src}},
    "6": {"class_type": "ImageScale", "inputs": {
        "image": ["5", 0], "width": W, "height": H,
        "upscale_method": "lanczos", "crop": "center"}},
    "7": {"class_type": "VAEEncode", "inputs": {
        "pixels": ["6", 0], "vae": ["1", 2]}},
    "8": {"class_type": "RepeatLatentBatch", "inputs": {
        "samples": ["7", 0], "amount": 16}},
    "9": {"class_type": "KSampler", "inputs": {
        "model": ["2", 0], "positive": ["3", 0], "negative": ["4", 0],
        "latent_image": ["8", 0], "seed": seed, "steps": 20, "cfg": 6.0,
        "sampler_name": "dpmpp_2m_sde", "scheduler": "karras",
        "denoise": denoise}},
    "10": {"class_type": "VAEDecode", "inputs": {
        "samples": ["9", 0], "vae": ["1", 2]}},
    "11": {"class_type": "RIFE VFI", "inputs": {
        "frames": ["10", 0], "ckpt_name": "rife49.pth", "multiplier": 3,
        "clear_cache_after_n_frames": 10, "fast_mode": True, "ensemble": True,
        "scale_factor": 1.0, "dtype": "float32", "torch_compile": False,
        "batch_size": 1}},
    "12": {"class_type": "SaveImage", "inputs": {
        "images": ["11", 0], "filename_prefix": prefix + "_interp"}},
    "13": {"class_type": "SaveImage", "inputs": {
        "images": ["10", 0], "filename_prefix": prefix + "_raw"}},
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
if "error" in res:
    print("PROMPT_ERROR:", json.dumps(res)[:2000], flush=True)
    sys.exit(4)
pid = res["prompt_id"]
print(f"queued prompt_id={pid} src={src} seed={seed} denoise={denoise}", flush=True)
while True:
    time.sleep(15)
    try:
        hist = get(f"/history/{pid}")
    except Exception as e:
        print(f"poll error: {e}", flush=True)
        time.sleep(10)
        continue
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
            print("STATUS_DETAIL:", json.dumps(status)[:3000], flush=True)
            sys.exit(2)
        break
    q = get("/queue")
    print(f"[{el}s] running={len(q.get('queue_running', []))} "
          f"pending={len(q.get('queue_pending', []))}", flush=True)
    if el > 3600:
        print("TIMEOUT", flush=True)
        sys.exit(3)
