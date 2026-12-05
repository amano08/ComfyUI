#!/usr/bin/env python3
"""Round 3: AnimateDiff img2vid for haru-open-best-p1.png — ACTION round.
Kept from round 2 (user-approved skeleton): 16 base frames 704x1024 +
RIFE x6 -> 91 frames, 15fps, ~6s; P1 character blocks verbatim.
Changes vs round 2:
  - Scene rewritten: masturbation (one hand between legs, fingering),
    reaction tags (parted lips, heavy breathing, trembling).
  - Motion tags describe the act's rhythm, not just breathing.
  - Denoise raised (default 0.70, round 2 was 0.60) so the arm/hand can
    actually leave the "hands on bed" pose and move.
Background fixation + GIF/MP4 encoding happen in post (bgfix_r3.py /
make_gif3.py) from the *_interp frames this driver saves.
Run ON Studio against the isolated ComfyUI instance (COMFY_PORT, default 8189).
"""
import json, os, sys, time, urllib.request

BASE = "http://127.0.0.1:" + os.environ.get("COMFY_PORT", "8189")
src = sys.argv[1] if len(sys.argv) > 1 else "haru_p1_src.png"
prefix = sys.argv[2] if len(sys.argv) > 2 else "ad_p1_r3"
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261131
denoise = float(sys.argv[4]) if len(sys.argv) > 4 else 0.70
W, H, FRAMES = 704, 1024, 16

# --- Character blocks: P1 verbatim (same as round 2 driver) ---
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
# --- Round 3 scene: the act, stated explicitly ---
SCENE_R3 = ("full body, from front, sitting on bed, legs spread wide, spread legs, knees bent, "
            "feet on bed, masturbation, fingering, one hand between legs, "
            "fingers touching pussy, rubbing pussy, hand between thighs, "
            "looking at viewer, parted lips, heavy breathing, flushed face, bedroom, "
            "indoors, white bed sheets, soft daylight from window")
TAIL = (", slightly wet skin, subtle body sweat, " + SCENE_R3 + ", bedroom, indoors, "
        "white bed sheets, natural soft lighting, anime illustration, (anime coloring:1.2), "
        "(very thin lineart:1.2), (lineless coloring:1.2)")
MOTION = (", rhythmic hand movement, moving fingers, rubbing motion, "
          "body trembling, slight hip movement, breathing, blinking, hair swaying")
POS = HEAD + HAIR + ", " + MID + BODY + TAIL + MOTION

NEG = ("worst quality, low quality, lowres, bad anatomy, bad hands, missing fingers, extra fingers, "
       "fewer fingers, text, watermark, logo, signature, jpeg artifacts, blurry, "
       "loli, child, underage, censored, mosaic censoring, bar censor, blur censor, "
       "extra limbs, fused limbs, huge breasts, gigantic breasts, sex toy, vibrator, dildo, jewel, gemstone, flame, glowing object")


def build_wf():
    return {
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


def post(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def get(path):
    with urllib.request.urlopen(BASE + path) as r:
        return json.loads(r.read())


t0 = time.time()
try:
    res = post("/prompt", {"prompt": build_wf()})
except urllib.error.HTTPError as e:
    print(f"HTTPError {e.code}: {e.read()[:1200]}", flush=True)
    sys.exit(4)
if "error" in res:
    print(f"PROMPT_ERROR: {json.dumps(res)[:1500]}", flush=True)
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
