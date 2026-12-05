#!/usr/bin/env python3
"""Round 5 keyframes: masked inpainting on P1 (832x1216).

The mask (prep_r5.py) covers only the groin + the path of her LEFT hand
(viewer's right). Each job redraws that zone with a different action
phase; the raw inpaint is then pasted back onto the untouched base
through an eroded / lightly feathered mask, so face, torso, the other
hand and the background stay pixel-identical P1 in every keyframe.

Same seed for the whole a-series (P1's own seed 20261131) so the
redrawn zone keeps one structural family; b-series = seed +10 retries.

Usage: kf_batch_r5.py [name ...]   (default: all a-series)
Runs ON Studio against the isolated instance :8189.
"""
import json, os, sys, time, urllib.request, uuid
import numpy as np
from PIL import Image
from scipy import ndimage

API = "http://127.0.0.1:8189"
CKPT = "prefectiousXLNSFW_v10.safetensors"
WORK = os.path.expanduser("~/ComfyUI/r5_work")

HEAD = ("masterpiece, best quality, amazing quality, very aesthetic, absurdres, highres, "
        "ultra-detailed, intricate details, 1girl, solo, adult woman, 20 years old, "
        "completely nude, nude, nipples, detailed nipples, {pussy}, ")
HAIR = "(straight black hair:1.25), (very long black hair:1.3)"
MID = ("long flowing hair, detailed hair strands, glossy hair highlights, "
       "(brown eyes:1.25), beautiful detailed eyes, detailed iris, multiple eye highlights, "
       "large eyes, round eyes, droopy eyes, natural eyelashes, "
       "gentle smile, blush, beautiful detailed face, "
       "youthful face, soft round face, plump cheeks, small nose, fresh dewy skin, "
       "detailed skin texture, smooth glossy skin, glistening skin, soft highlights on skin, "
       "skin color gradient, gradient shading, soft shading, detailed shadows, ")
BODY = "(soft body:1.05), (medium breasts:1.2), curvy hips, slim waist"
TAIL = (", slightly wet skin, subtle body sweat, {scene}, bedroom, indoors, white bed sheets, "
        "natural soft lighting, anime illustration, (anime coloring:1.2), "
        "(very thin lineart:1.2), (lineless coloring:1.2)")
SCENE_BASE = ("full body, from front, sitting on bed, legs spread wide, spread legs, "
              "knees bent, feet on bed, looking at viewer, gentle smile")
REST = ", other hand resting on bed beside hip"

NEG = ("worst quality, low quality, lowres, bad anatomy, bad hands, missing fingers, "
       "extra fingers, fewer fingers, text, watermark, logo, signature, jpeg artifacts, "
       "blurry, loli, child, underage, censored, mosaic censoring, bar censor, blur censor, "
       "extra limbs, fused limbs, huge breasts, gigantic breasts, "
       "sex toy, vibrator, dildo, jewel, gemstone, flame, glowing object, "
       "extra hands, extra arms, multiple hands, deformed hand, malformed hand")

HAND = (", (own hand on pussy:1.3), visible hand, forearm resting on inner thigh, "
        "hand reaching between legs")
PHASES = {
    "guri":  ("detailed pussy, spread pussy, open pussy, visible clitoris, swollen clitoris",
              HAND + ", (fingering:1.15), fingertips rubbing clitoris, fingers pressing on clitoris, masturbation" + REST),
    "deep":  ("detailed pussy, open pussy, fingers inserted in pussy",
              HAND + ", (fingering:1.2), two fingers inserted deep into pussy, fingers inside pussy, knuckles visible" + REST),
    "out":   ("detailed pussy, spread pussy, open pussy, wet pussy, glistening pussy",
              HAND + ", wet fingers just pulled out of pussy, fingertips resting on labia, glistening wet fingers" + REST),
    "kupaa": ("detailed pussy, spread pussy, wide open pussy, gaping pussy, visible inner walls",
              HAND + ", fingers spreading pussy wide open, fingers hooking labia and pulling them apart, showing inside of pussy" + REST),
    "mid":   ("detailed pussy, open pussy, fingertip inside pussy",
              HAND + ", (fingering:1.15), one finger half inserted into pussy, fingertip inside pussy" + REST),
}

# name -> (phase, seed)
JOBS = {
    "guri_a":  ("guri", 20261131),
    "deep_a":  ("deep", 20261131),
    "out_a":   ("out", 20261131),
    "kupaa_a": ("kupaa", 20261131),
    "guri_b":  ("guri", 20261141),
    "deep_b":  ("deep", 20261141),
    "out_b":   ("out", 20261141),
    "kupaa_b": ("kupaa", 20261141),
    "mid_a":   ("mid", 20261131),
    "mid_b":   ("mid", 20261141),
}

def build_pos(phase):
    pussy, act = PHASES[phase]
    return HEAD.format(pussy=pussy) + HAIR + ", " + MID + BODY + TAIL.format(scene=SCENE_BASE + act)

def workflow(pos, seed, prefix):
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": pos, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": NEG, "clip": ["1", 1]}},
        "4": {"class_type": "LoadImage", "inputs": {"image": "r5_base.png"}},
        "5": {"class_type": "LoadImage", "inputs": {"image": "r5_mask.png"}},
        "6": {"class_type": "ImageToMask", "inputs": {"image": ["5", 0], "channel": "red"}},
        "7": {"class_type": "VAEEncodeForInpaint", "inputs": {"pixels": ["4", 0], "vae": ["1", 2],
              "mask": ["6", 0], "grow_mask_by": 6}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0],
              "negative": ["3", 0], "latent_image": ["7", 0], "seed": seed, "steps": 30,
              "cfg": 6.0, "sampler_name": "dpmpp_2m_sde", "scheduler": "karras", "denoise": 1.0}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["1", 2]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": prefix}},
    }

_soft = None
def soft_mask():
    global _soft
    if _soft is None:
        m = np.asarray(Image.open(os.path.join(WORK, "r5_mask.png")).convert("L")) > 127
        m = ndimage.binary_erosion(m, iterations=2)
        f = ndimage.gaussian_filter(m.astype(np.float32), sigma=1.2)
        _soft = np.clip(f, 0, 1)
    return _soft

def paste_back(raw_path, out_path):
    base = np.asarray(Image.open(os.path.join(WORK, "r5_base.png")).convert("RGB")).astype(np.float32)
    raw = np.asarray(Image.open(raw_path).convert("RGB")).astype(np.float32)
    s = soft_mask()[..., None]
    out = raw * s + base * (1 - s)
    Image.fromarray(out.astype(np.uint8)).save(out_path)

def run_one(name):
    phase, seed = JOBS[name]
    prefix = f"r5_raw_{name}"
    wf = workflow(build_pos(phase), seed, prefix)
    body = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode()
    req = urllib.request.Request(API + "/prompt", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        pid = json.load(r)["prompt_id"]
    print(f"[{name}] queued {pid} phase={phase} seed={seed}", flush=True)
    t0 = time.time()
    while True:
        time.sleep(8)
        with urllib.request.urlopen(API + "/history/" + pid) as r:
            hist = json.load(r)
        if pid in hist:
            st = hist[pid].get("status", {})
            if st.get("status_str") == "error":
                print(f"[{name}] ERROR {st}", flush=True)
                return
            files = []
            for node in hist[pid].get("outputs", {}).values():
                for im in node.get("images", []):
                    files.append(im)
            if not files:
                print(f"[{name}] NO OUTPUT", flush=True)
                return
            im = files[0]
            url = (API + "/view?filename=" + urllib.parse.quote(im["filename"])
                   + "&subfolder=" + urllib.parse.quote(im.get("subfolder", ""))
                   + "&type=" + im.get("type", "output"))
            raw_path = os.path.join(WORK, f"raw_{name}.png")
            urllib.request.urlretrieve(url, raw_path)
            out_path = os.path.join(WORK, f"kf_{name}.png")
            paste_back(raw_path, out_path)
            print(f"[{name}] done in {time.time()-t0:.0f}s -> {out_path}", flush=True)
            return
        if time.time() - t0 > 1200:
            print(f"[{name}] TIMEOUT", flush=True)
            return

names = sys.argv[1:] or ["guri_a", "deep_a", "out_a", "kupaa_a"]
for n in names:
    run_one(n)
print("KF_DONE")
