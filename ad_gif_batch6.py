#!/usr/bin/env python3
"""Round 6: pose-guided dance v2 (AnimateDiff + ControlNet OpenPose).

Changes vs round 4 (ad_gif_batch4.py):
  - 24 real frames (was 16) from a denser pose sequence (r6poses/,
    make_poses_r6.py) -> adjacent-pose displacement ~2/3 of r4, which
    was the main cause of arms vanishing / hands crushing between poses.
  - Working resolution 832x1216 (was 704x1024); delivery downscales to
    704 wide in the encoder, so softness is squeezed by downscaling.
  - RIFE multiplier 4 -> 24 + 23*3 = 93 frames (~6.2s at 15fps).
  - Node ids renumbered (pose LoadImage 100.., ImageBatch 130..,
    ControlNet 80/81/82) because 24 chained batches would collide with
    the r4 numbering (60/61).

Usage: ad_gif_batch6.py <src.png> <prefix> <seed> <denoise> <mode> [cn_strength]
Runs ON Studio against the isolated instance (COMFY_PORT, default 8189).
"""
import json, os, sys, time, urllib.request

BASE = "http://127.0.0.1:" + os.environ.get("COMFY_PORT", "8189")
src = sys.argv[1] if len(sys.argv) > 1 else "haru_stand_src.png"
prefix = sys.argv[2] if len(sys.argv) > 2 else "ad_dance_r6"
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261152
denoise = float(sys.argv[4]) if len(sys.argv) > 4 else 0.75
mode = sys.argv[5] if len(sys.argv) > 5 else "i2i"
cn_strength = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0
W, H, FRAMES = 832, 1216, 24
CN_MODEL = "cn-openpose-sdxl-xinsir.safetensors"

# --- prompts identical to round 4 (comparability); face motion is post-edit
HEAD = ("masterpiece, best quality, amazing quality, very aesthetic, absurdres, highres, "
        "ultra-detailed, intricate details, 1girl, solo, adult woman, 20 years old, "
        "completely nude, nude, nipples, detailed nipples, detailed pussy, ")
HAIR = "(black hair:1.2), medium hair, bangs, see-through bangs"
EYES = "large eyes, round eyes, droopy eyes, natural eyelashes"
FACE = "youthful face, soft round face, plump cheeks, small nose, fresh dewy skin"
MID = ("detailed hair strands, glossy hair highlights, "
       "(brown eyes:1.25), beautiful detailed eyes, detailed iris, multiple eye highlights, "
       + EYES + ", gentle smile, blush, beautiful detailed face, " + FACE + ", "
       "detailed skin texture, smooth glossy skin, glistening skin, soft highlights on skin, "
       "skin color gradient, gradient shading, soft shading, detailed shadows, ")
BODY = "(soft body:1.05), (medium breasts:1.2), curvy hips, slim waist"
SCENE = ("full body, standing, from front, dancing pose, one arm raised, other arm out to the side, "
         "legs straight, feet apart, looking at viewer, gentle smile, plain background, "
         "simple background, solid color background, indoors")
TAIL = (", slightly wet skin, subtle body sweat, " + SCENE + ", "
        "natural soft lighting, anime illustration, (anime coloring:1.2), (very thin lineart:1.2), "
        "(lineless coloring:1.2)")
MOTION = ", dancing, swaying hips, waving hand, rhythmic body movement, hair swaying, blinking"
POS = HEAD + HAIR + ", " + MID + BODY + TAIL + MOTION

NEG = ("worst quality, low quality, lowres, bad anatomy, bad hands, missing fingers, extra fingers, "
       "fewer fingers, text, watermark, logo, signature, jpeg artifacts, blurry, "
       "loli, child, underage, censored, mosaic censoring, bar censor, blur censor, "
       "huge breasts, gigantic breasts, hair over face, hair between eyes, "
       "extra limbs, fused limbs, sitting, kneeling, cropped, out of frame")


def build_wf(cn_advanced):
    wf = {
        "1": {"class_type": "CheckpointLoaderSimple",
              "inputs": {"ckpt_name": "prefectiousXLNSFW_v10.safetensors"}},
        "2": {"class_type": "ADE_AnimateDiffLoaderWithContext", "inputs": {
            "model": ["1", 0], "model_name": "mm_sdxl_v10beta_fp16.safetensors",
            "beta_schedule": "linear (AnimateDiff-SDXL)"}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": POS}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": NEG}},
        "80": {"class_type": "ControlNetLoader", "inputs": {"control_net_name": CN_MODEL}},
    }
    # pose batch: 24 LoadImage (nodes 100..123) chained via ImageBatch (130..152)
    for i in range(FRAMES):
        wf[str(100 + i)] = {"class_type": "LoadImage",
                            "inputs": {"image": f"r6poses/pose_{i:02d}.png"}}
    prev = ["100", 0]
    for i in range(1, FRAMES):
        nid = str(130 + i - 1)
        wf[nid] = {"class_type": "ImageBatch",
                   "inputs": {"image1": prev, "image2": [str(100 + i), 0]}}
        prev = [nid, 0]
    pose_batch = prev
    if cn_advanced:
        wf["81"] = {"class_type": "ControlNetApplyAdvanced", "inputs": {
            "positive": ["3", 0], "negative": ["4", 0], "control_net": ["80", 0],
            "image": pose_batch, "strength": cn_strength,
            "start_percent": 0.0, "end_percent": 1.0}}
        pos_ref, neg_ref = ["81", 0], ["81", 1]
    else:
        wf["81"] = {"class_type": "ControlNetApply", "inputs": {
            "conditioning": ["3", 0], "control_net": ["80", 0],
            "image": pose_batch, "strength": cn_strength}}
        wf["82"] = {"class_type": "ControlNetApply", "inputs": {
            "conditioning": ["4", 0], "control_net": ["80", 0],
            "image": pose_batch, "strength": cn_strength}}
        pos_ref, neg_ref = ["81", 0], ["82", 0]
    if mode == "i2i":
        wf["5"] = {"class_type": "LoadImage", "inputs": {"image": src}}
        wf["6"] = {"class_type": "ImageScale", "inputs": {
            "image": ["5", 0], "width": W, "height": H,
            "upscale_method": "lanczos", "crop": "center"}}
        wf["7"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["6", 0], "vae": ["1", 2]}}
        wf["8"] = {"class_type": "RepeatLatentBatch", "inputs": {
            "samples": ["7", 0], "amount": FRAMES}}
        latent_ref = ["8", 0]
        dn = denoise
    else:
        wf["8"] = {"class_type": "EmptyLatentImage", "inputs": {
            "width": W, "height": H, "batch_size": FRAMES}}
        latent_ref = ["8", 0]
        dn = 1.0
    wf["9"] = {"class_type": "KSampler", "inputs": {
        "model": ["2", 0], "positive": pos_ref, "negative": neg_ref,
        "latent_image": latent_ref, "seed": seed, "steps": 20, "cfg": 6.0,
        "sampler_name": "dpmpp_2m_sde", "scheduler": "karras", "denoise": dn}}
    wf["10"] = {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["1", 2]}}
    wf["11"] = {"class_type": "RIFE VFI", "inputs": {
        "frames": ["10", 0], "ckpt_name": "rife49.pth", "multiplier": 4,
        "clear_cache_after_n_frames": 10, "fast_mode": True, "ensemble": True,
        "scale_factor": 1.0, "dtype": "float32", "torch_compile": False,
        "batch_size": 1}}
    wf["12"] = {"class_type": "SaveImage", "inputs": {
        "images": ["11", 0], "filename_prefix": prefix + "_interp"}}
    wf["13"] = {"class_type": "SaveImage", "inputs": {
        "images": ["10", 0], "filename_prefix": prefix + "_raw"}}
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
for adv in [True, False]:
    try:
        res = post("/prompt", {"prompt": build_wf(adv)})
    except urllib.error.HTTPError as e:
        print(f"attempt cn_advanced={adv} HTTPError {e.code}: {e.read()[:800]}", flush=True)
        res = None
        continue
    if "error" in res:
        print(f"attempt cn_advanced={adv} PROMPT_ERROR: {json.dumps(res)[:1500]}", flush=True)
        res = None
        continue
    print(f"submitted cn_advanced={adv}", flush=True)
    break
if res is None:
    print("ALL_ATTEMPTS_FAILED", flush=True)
    sys.exit(4)

pid = res["prompt_id"]
print(f"queued prompt_id={pid} mode={mode} seed={seed} denoise={denoise} cn={cn_strength}", flush=True)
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
    if el > 7200:
        print("TIMEOUT", flush=True)
        sys.exit(3)
print(f"TOTAL {int(time.time()-t0)}s", flush=True)
