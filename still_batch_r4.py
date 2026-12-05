#!/usr/bin/env python3
"""Round 4 prep: standing full-body nude still of Haru (A2+C2+final hair).

Same recipe/workflow shape as hair_pose_batch.py (base 832x1216, steps 30,
hires latent 1.5x + 20 steps denoise 0.5), scene swapped to a standing
dance pose on a plain background so it can serve as the img2img base for
the pose-guided dance animation. Runs against the isolated instance
(COMFY_PORT, default 8189). Two seeds; pick the better full-body framing.
"""
import json, os, time, urllib.request, uuid, sys

API = "http://127.0.0.1:" + os.environ.get("COMFY_PORT", "8189")
CKPT = "prefectiousXLNSFW_v10.safetensors"

HAIR_NEW = "(black hair:1.2), medium hair, bangs, see-through bangs"
EYES = "large eyes, round eyes, droopy eyes, natural eyelashes"
FACE = "youthful face, soft round face, plump cheeks, small nose, fresh dewy skin"

NEG = ("worst quality, low quality, lowres, bad anatomy, bad hands, missing fingers, extra fingers, "
       "fewer fingers, text, watermark, logo, signature, jpeg artifacts, blurry, "
       "loli, child, underage, censored, mosaic censoring, bar censor, blur censor, "
       "huge breasts, gigantic breasts, hair over face, hair between eyes, "
       "extra limbs, fused limbs, sitting, kneeling, cropped, out of frame")

HEAD = ("masterpiece, best quality, amazing quality, very aesthetic, absurdres, highres, ultra-detailed, "
        "intricate details, 1girl, solo, adult woman, 20 years old, completely nude, nude, nipples, "
        "detailed nipples, detailed pussy, ")
MID = ("detailed hair strands, glossy hair highlights, "
       "(brown eyes:1.25), beautiful detailed eyes, detailed iris, multiple eye highlights, " + EYES + ", "
       "gentle smile, blush, beautiful detailed face, " + FACE + ", "
       "detailed skin texture, smooth glossy skin, glistening skin, soft highlights on skin, skin color gradient, "
       "gradient shading, soft shading, detailed shadows, ")
BODY_C2 = "(soft body:1.05), (medium breasts:1.2), curvy hips, slim waist"
SCENE = ("full body, standing, from front, dancing pose, one arm raised, other arm out to the side, "
         "legs straight, feet apart, looking at viewer, gentle smile, plain background, "
         "simple background, solid color background, indoors")
TAIL = (", slightly wet skin, subtle body sweat, " + SCENE + ", "
        "natural soft lighting, anime illustration, (anime coloring:1.2), (very thin lineart:1.2), "
        "(lineless coloring:1.2)")
POS = HEAD + HAIR_NEW + ", " + MID + BODY_C2 + TAIL

JOBS = [("haru_stand_s1", 20261151), ("haru_stand_s2", 20261152)]


def workflow(seed, prefix):
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": POS, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": NEG, "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 832, "height": 1216, "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0],
              "latent_image": ["4", 0], "seed": seed, "steps": 30, "cfg": 6.0,
              "sampler_name": "dpmpp_2m_sde", "scheduler": "karras", "denoise": 1.0}},
        "6": {"class_type": "LatentUpscaleBy", "inputs": {"samples": ["5", 0], "upscale_method": "bislerp", "scale_by": 1.5}},
        "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0],
              "latent_image": ["6", 0], "seed": seed, "steps": 20, "cfg": 6.0,
              "sampler_name": "dpmpp_2m_sde", "scheduler": "karras", "denoise": 0.5}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["1", 2]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": prefix}},
    }


def run_one(prefix, seed):
    body = json.dumps({"prompt": workflow(seed, prefix), "client_id": str(uuid.uuid4())}).encode()
    req = urllib.request.Request(API + "/prompt", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        pid = json.load(r)["prompt_id"]
    print(f"[{prefix}] queued {pid}", flush=True)
    t0 = time.time()
    while True:
        time.sleep(10)
        with urllib.request.urlopen(API + "/history/" + pid) as r:
            hist = json.load(r)
        if pid in hist:
            outs = hist[pid].get("outputs", {})
            files = []
            for node in outs.values():
                for im in node.get("images", []):
                    files.append(im["filename"])
            print(f"[{prefix}] done in {time.time()-t0:.0f}s -> {files}", flush=True)
            return files
        if time.time() - t0 > 1200:
            print(f"[{prefix}] TIMEOUT", flush=True)
            return []


only = sys.argv[1] if len(sys.argv) > 1 else None
for prefix, seed in JOBS:
    if only and only not in prefix:
        continue
    run_one(prefix, seed)
print("ALL DONE", flush=True)
