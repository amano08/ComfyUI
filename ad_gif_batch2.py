#!/usr/bin/env python3
"""Round 2: AnimateDiff img2vid for haru-open-best-p1.png.
Fixes vs round 1: denoise 0.60 (was 0.85), 704x1024 (was 576x1024),
prompt = the still's own P1 prompt verbatim (+ subtle motion tags).
Frame-count attempts: 32 frames thrashed memory (37s->174s/it,
compressor ~37GB, interrupted at step 3); 24 frames degraded the same
way (34s->117s/it by step 8, interrupted). Final config: 16 base frames
(round-1-proven batch) + RIFE x6 -> 91 frames, ~15fps x ~6.1s GIF.
The smoothness target is met via interpolation instead of base frames.
Run ON Studio against the isolated ComfyUI instance (COMFY_PORT, default 8189).
"""
import json, os, sys, time, urllib.request

BASE = "http://127.0.0.1:" + os.environ.get("COMFY_PORT", "8189")
src = sys.argv[1] if len(sys.argv) > 1 else "haru_p1_src.png"
prefix = sys.argv[2] if len(sys.argv) > 2 else "ad_p1_r2"
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261131
denoise = float(sys.argv[4]) if len(sys.argv) > 4 else 0.60
W, H, FRAMES = 704, 1024, 16

# --- P1's exact prompt (bust_batch.py: HEAD + HAIR + MID + BODY_C1 + TAIL/SCENE_OPEN)
HEAD = ("masterpiece, best quality, amazing quality, very aesthetic, absurdres, highres, "
        "ultra-detailed, intricate details, 1girl, solo, adult woman, 20 years old, "
        "completely nude, nude, nipples, detailed nipples, "
        "detailed pussy, spread pussy, open pussy, ")
HAIR = "(straight black hair:1.25), (very long black hair:1.3)"
EYES = "large eyes, round eyes, droopy eyes, natural eyelashes"
FACE = "youthful face, soft round face, plump cheeks, small nose, fresh dewy skin"
MID = ("long flowing hair, detailed hair strands, glossy hair highlights, "
       "(brown eyes:1.25), beautiful detailed eyes, detailed iris, multiple eye highlights, "
       + EYES + ", gentle smile, blush, beautiful detailed face, " + FACE + ", "
       "detailed skin texture, smooth glossy skin, glistening skin, soft highlights on skin, "
       "skin color gradient, gradient shading, soft shading, detailed shadows, ")
BODY = "(soft body:1.05), (medium breasts:1.2), curvy hips, slim waist"
SCENE_OPEN = ("full body, from front, sitting on bed, legs spread wide, spread legs, knees bent, "
              "feet on bed, hands on bed beside hips, looking at viewer, gentle smile, bedroom, "
              "indoors, white bed sheets, soft daylight from window")
TAIL = (", slightly wet skin, subtle body sweat, " + SCENE_OPEN + ", bedroom, indoors, "
        "white bed sheets, natural soft lighting, anime illustration, (anime coloring:1.2), "
        "(very thin lineart:1.2), (lineless coloring:1.2)")
MOTION = ", breathing, gentle body sway, hair swaying, blinking"
POS = HEAD + HAIR + ", " + MID + BODY + TAIL + MOTION

NEG = ("worst quality, low quality, lowres, bad anatomy, bad hands, missing fingers, extra fingers, "
       "fewer fingers, text, watermark, logo, signature, jpeg artifacts, blurry, "
       "loli, child, underage, censored, mosaic censoring, bar censor, blur censor, "
       "extra limbs, fused limbs, huge breasts, gigantic breasts")


def build_wf(with_context):
    wf = {
        "1": {"class_type": "CheckpointLoaderSimple",
              "inputs": {"ckpt_name": "prefectiousXLNSFW_v10.safetensors"}},
        "2": {"class_type": "ADE_AnimateDiffLoaderWithContext", "inputs": {
            "model": ["1", 0], "model_name": "mm_sdxl_v10beta_fp16.safetensors",
            "beta_schedule": "linear (AnimateDiff-SDXL)"}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": POS}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": NEG}},
        "5": {"class_type": "LoadImage", "inputs": {"image": src}},
        "6": {"class_type": "ImageScale", "inputs": {
            "image": ["5", 0], "width": W, "height": H,
            "upscale_method": "lanczos", "crop": "center"}},
        "7": {"class_type": "VAEEncode", "inputs": {"pixels": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": "RepeatLatentBatch", "inputs": {
            "samples": ["7", 0], "amount": FRAMES}},
        "9": {"class_type": "KSampler", "inputs": {
            "model": ["2", 0], "positive": ["3", 0], "negative": ["4", 0],
            "latent_image": ["8", 0], "seed": seed, "steps": 20, "cfg": 6.0,
            "sampler_name": "dpmpp_2m_sde", "scheduler": "karras", "denoise": denoise}},
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["1", 2]}},
        "11": {"class_type": "RIFE VFI", "inputs": {
            "frames": ["10", 0], "ckpt_name": "rife49.pth", "multiplier": 6,
            "clear_cache_after_n_frames": 10, "fast_mode": True, "ensemble": True,
            "scale_factor": 1.0, "dtype": "float32", "torch_compile": False,
            "batch_size": 1}},
        "12": {"class_type": "SaveImage", "inputs": {
            "images": ["11", 0], "filename_prefix": prefix + "_interp"}},
        "13": {"class_type": "SaveImage", "inputs": {
            "images": ["10", 0], "filename_prefix": prefix + "_raw"}},
    }
    if with_context:
        wf["2c"] = {"class_type": "ADE_UniformContextOptions", "inputs": {
            "context_length": FRAMES, "context_stride": 16, "context_overlap": 8,
            "fuse_method": "flat", "use_on_equal_length": True,
            "start_percent": 0.0, "guarantee_steps": 1}}
        wf["2"]["inputs"]["context_options"] = ["2c", 0]
    return wf


def post(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def get(path):
    with urllib.request.urlopen(BASE + path) as r:
        return json.loads(r.read())


t0 = time.time()
res = None
for attempt, wc in enumerate([True, False]):
    try:
        res = post("/prompt", {"prompt": build_wf(wc)})
    except urllib.error.HTTPError as e:
        print(f"attempt ctx={wc} HTTPError {e.code}: {e.read()[:800]}", flush=True)
        res = None
        continue
    if "error" in res:
        print(f"attempt ctx={wc} PROMPT_ERROR: {json.dumps(res)[:1500]}", flush=True)
        res = None
        continue
    print(f"submitted with_context={wc}", flush=True)
    break
if res is None:
    print("ALL_ATTEMPTS_FAILED", flush=True)
    sys.exit(4)

pid = res["prompt_id"]
print(f"queued prompt_id={pid} src={src} seed={seed} denoise={denoise} frames={FRAMES}", flush=True)
while True:
    time.sleep(20)
    try:
        hist = get(f"/history/{pid}")
    except Exception as e:
        print(f"poll error: {e}", flush=True)
        continue
    el = int(time.time() - t0)
    if pid in hist:
        entry = hist[pid]
        status = entry.get("status", {})
        print(f"done in {el}s status={status.get('status_str')}", flush=True)
        outs = []
        for nid, node_out in entry.get("outputs", {}).items():
            for img in node_out.get("images", []):
                outs.append((nid, img["filename"]))
        print("outputs:", json.dumps(outs), flush=True)
        if status.get("status_str") != "success":
            print("STATUS_DETAIL:", json.dumps(status)[:3000], flush=True)
            sys.exit(2)
        break
    try:
        q = get("/queue")
        print(f"[{el}s] running={len(q.get('queue_running', []))} "
              f"pending={len(q.get('queue_pending', []))}", flush=True)
    except Exception:
        print(f"[{el}s] waiting", flush=True)
    if el > 5400:
        print("TIMEOUT", flush=True)
        sys.exit(3)
print(f"TOTAL {int(time.time()-t0)}s", flush=True)
