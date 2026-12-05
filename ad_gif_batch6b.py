#!/usr/bin/env python3
"""Round 6 attempt 2: chunked pose-guided dance generation.

Attempt 1 (single 24-frame batch at 832x1216, CN 1.0) died of MPS
memory proliferation: step 1 = 78s/it, step 2 = 2323s/it (swap
thrashing); aborted via /interrupt at 4828s with 2/20 steps done.

This driver keeps every requirement (24 real frames, 832x1216 working
res, pose guidance, same prompts/seed/denoise/CN) but submits the
sequence as 3 chunks of 8 frames. Each chunk is an independent
AnimateDiff batch anchored to the SAME source still (i2i) with its own
8-pose ControlNet batch and the SAME seed, so rendering style stays
consistent; the pose sequence itself carries the motion across chunk
boundaries. No in-workflow RIFE (interpolation is re-run afterwards on
the QA-fixed / face-edited frames via rife_r6.py).

Usage: ad_gif_batch6b.py <src.png> <seed> <denoise> <cn_strength>
Runs ON Studio against :8189 (COMFY_PORT). Outputs per chunk:
ad_dance_r6_c{k}_00001_.png .. _00008_.png in ~/ComfyUI/output.
"""
import json, os, sys, time, urllib.request

BASE = "http://127.0.0.1:" + os.environ.get("COMFY_PORT", "8189")
src = sys.argv[1] if len(sys.argv) > 1 else "haru_stand_src.png"
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261152
denoise = float(sys.argv[3]) if len(sys.argv) > 3 else 0.75
cn_strength = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
W, H = 832, 1216
CHUNK = 8
NCH = 3
CN_MODEL = "cn-openpose-sdxl-xinsir.safetensors"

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


def build_wf(k):
    first = k * CHUNK
    wf = {
        "1": {"class_type": "CheckpointLoaderSimple",
              "inputs": {"ckpt_name": "prefectiousXLNSFW_v10.safetensors"}},
        "2": {"class_type": "ADE_AnimateDiffLoaderWithContext", "inputs": {
            "model": ["1", 0], "model_name": "mm_sdxl_v10beta_fp16.safetensors",
            "beta_schedule": "linear (AnimateDiff-SDXL)"}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": POS}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": NEG}},
        "80": {"class_type": "ControlNetLoader", "inputs": {"control_net_name": CN_MODEL}},
        "5": {"class_type": "LoadImage", "inputs": {"image": src}},
        "6": {"class_type": "ImageScale", "inputs": {
            "image": ["5", 0], "width": W, "height": H,
            "upscale_method": "lanczos", "crop": "center"}},
        "7": {"class_type": "VAEEncode", "inputs": {"pixels": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": "RepeatLatentBatch", "inputs": {
            "samples": ["7", 0], "amount": CHUNK}},
    }
    for i in range(CHUNK):
        wf[str(100 + i)] = {"class_type": "LoadImage",
                            "inputs": {"image": f"r6poses/pose_{first + i:02d}.png"}}
    prev = ["100", 0]
    for i in range(1, CHUNK):
        nid = str(130 + i - 1)
        wf[nid] = {"class_type": "ImageBatch",
                   "inputs": {"image1": prev, "image2": [str(100 + i), 0]}}
        prev = [nid, 0]
    wf["81"] = {"class_type": "ControlNetApplyAdvanced", "inputs": {
        "positive": ["3", 0], "negative": ["4", 0], "control_net": ["80", 0],
        "image": prev, "strength": cn_strength,
        "start_percent": 0.0, "end_percent": 1.0}}
    wf["9"] = {"class_type": "KSampler", "inputs": {
        "model": ["2", 0], "positive": ["81", 0], "negative": ["81", 1],
        "latent_image": ["8", 0], "seed": seed, "steps": 20, "cfg": 6.0,
        "sampler_name": "dpmpp_2m_sde", "scheduler": "karras", "denoise": denoise}}
    wf["10"] = {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["1", 2]}}
    wf["13"] = {"class_type": "SaveImage", "inputs": {
        "images": ["10", 0], "filename_prefix": f"ad_dance_r6_c{k}"}}
    return wf


def post(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def get(path):
    with urllib.request.urlopen(BASE + path) as r:
        return json.loads(r.read())


t_all = time.time()
for k in range(NCH):
    t0 = time.time()
    res = post("/prompt", {"prompt": build_wf(k)})
    if "error" in res:
        print(f"chunk {k} PROMPT_ERROR: {json.dumps(res)[:1500]}", flush=True)
        sys.exit(4)
    pid = res["prompt_id"]
    print(f"chunk {k} queued pid={pid} poses {k*CHUNK}..{k*CHUNK+CHUNK-1}", flush=True)
    while True:
        time.sleep(20)
        try:
            hist = get(f"/history/{pid}")
        except Exception as e:
            print(f"chunk {k} poll error: {e}", flush=True)
            continue
        el = int(time.time() - t0)
        if pid in hist:
            entry = hist[pid]
            status = entry.get("status", {})
            outs = []
            for node_out in entry.get("outputs", {}).values():
                for img in node_out.get("images", []):
                    outs.append(img["filename"])
            print(f"chunk {k} done in {el}s status={status.get('status_str')} "
                  f"outputs={len(outs)}", flush=True)
            if status.get("status_str") != "success":
                print("STATUS_DETAIL:", json.dumps(status)[:3000], flush=True)
                sys.exit(2)
            break
        if el % 300 < 20:
            print(f"chunk {k} [{el}s] running", flush=True)
        if el > 5400:
            print(f"chunk {k} TIMEOUT", flush=True)
            sys.exit(3)
print(f"ALL_CHUNKS_DONE TOTAL {int(time.time()-t_all)}s", flush=True)
