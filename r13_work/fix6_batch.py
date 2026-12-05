#!/usr/bin/env python3
"""Stage 1 of test 6: remove cross-hatch line work from the inner-labia
area of kf_r19guri2.png by masked inpaint on isolated ComfyUI :8189.

Candidates: 4x crop-upscale inpaint (crop (304,576)-(560,928) x3 ->
768x1056) + 2x native full-frame inpaint. Composite back with the
r14 soft-mask method (erode + gaussian feather + band color match) so
pixels outside the native polygon mask stay identical to the source.
Runs ON Studio. Outputs to ~/ComfyUI/r13_work/fix6_cand<N>.png.
"""
import json, os, sys, time, urllib.request, urllib.parse, uuid
import numpy as np
from PIL import Image
from scipy import ndimage

API = "http://127.0.0.1:8189"
CKPT = "prefectiousXLNSFW_v10.safetensors"
WORK = os.path.expanduser("~/ComfyUI/r13_work")
os.makedirs(WORK, exist_ok=True)

POS = ("masterpiece, best quality, very aesthetic, absurdres, highres, "
       "1girl, solo, adult woman, 20 years old, completely nude, close-up, "
       "spread pussy, detailed pussy, smooth pink inner labia, "
       "smooth soft shading, clean smooth gradient, glossy wet skin, "
       "glistening skin, fingertips touching clitoris, white bed sheets, "
       "bedroom, indoors, natural soft lighting, anime illustration, "
       "(anime coloring:1.2), (lineless coloring:1.2)")
NEG = ("worst quality, low quality, lowres, bad anatomy, bad hands, "
       "missing fingers, extra fingers, fewer fingers, text, watermark, "
       "logo, signature, jpeg artifacts, blurry, loli, child, underage, "
       "censored, mosaic censoring, bar censor, crosshatch, cross-hatching, "
       "hatching, hatched lines, diagonal lines, net pattern, mesh pattern, "
       "sketchy lines, scratchy lines, dense lineart, stippling, "
       "dark red blotches, muddy colors, deformed, huge breasts, gigantic breasts")

CROP_BOX = (304, 576, 560, 928)  # native box, 256x352 -> x3 = 768x1056

JOBS = [
    # (name, variant, seed, grow_mask_by)
    ("cand1", "crop", 61101, 18),
    ("cand2", "crop", 61102, 18),
    ("cand3", "crop", 61103, 24),
    ("cand4", "crop", 61104, 12),
    ("cand5", "full", 61105, 6),
    ("cand6", "full", 61106, 6),
]


def workflow(variant, seed, grow, prefix):
    if variant == "crop":
        src_img, mask_img = "fix6_src_crop.png", "fix6_mask_crop.png"
    else:
        src_img, mask_img = "fix6_src_full.png", "fix6_mask_full.png"
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": POS, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": NEG, "clip": ["1", 1]}},
        "4": {"class_type": "LoadImage", "inputs": {"image": src_img}},
        "5": {"class_type": "LoadImage", "inputs": {"image": mask_img}},
        "6": {"class_type": "ImageToMask", "inputs": {"image": ["5", 0], "channel": "red"}},
        "7": {"class_type": "VAEEncodeForInpaint", "inputs": {"pixels": ["4", 0], "vae": ["1", 2],
              "mask": ["6", 0], "grow_mask_by": grow}},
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
        m = np.asarray(Image.open(os.path.expanduser("~/ComfyUI/input/fix6_mask_full.png")).convert("L")) > 127
        m = ndimage.binary_erosion(m, iterations=2)
        f = ndimage.gaussian_filter(m.astype(np.float32), sigma=1.2)
        _soft = np.clip(f, 0, 1)
    return _soft


def paste_back(raw_full, out_path):
    base = np.asarray(Image.open(os.path.expanduser("~/ComfyUI/input/fix6_src_full.png")).convert("RGB")).astype(np.float32)
    raw = raw_full.astype(np.float32)
    s = soft_mask()
    band = (s > 0.03) & (s < 0.97)
    if band.any():
        off = np.clip((raw - base)[band].mean(axis=0), -6, 6)
        raw = np.clip(raw - off[None, None, :] * s[..., None], 0, 255)
    out = np.clip(raw * s[..., None] + base * (1 - s[..., None]), 0, 255)
    Image.fromarray(out.astype(np.uint8)).save(out_path)


def run_one(name, variant, seed, grow):
    prefix = f"fix6_raw_{name}"
    wf = workflow(variant, seed, grow, prefix)
    body = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode()
    req = urllib.request.Request(API + "/prompt", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        pid = json.load(r)["prompt_id"]
    print(f"[{name}] queued {pid} variant={variant} seed={seed} grow={grow}", flush=True)
    t0 = time.time()
    while True:
        time.sleep(6)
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
            raw_path = os.path.join(WORK, f"fix6_raw_{name}.png")
            urllib.request.urlretrieve(url, raw_path)
            raw = np.asarray(Image.open(raw_path).convert("RGB"))
            if variant == "crop":
                small = Image.fromarray(raw).resize((256, 352), Image.LANCZOS)
                full = np.asarray(Image.open(os.path.expanduser("~/ComfyUI/input/fix6_src_full.png")).convert("RGB")).copy()
                full[CROP_BOX[1]:CROP_BOX[3], CROP_BOX[0]:CROP_BOX[2]] = np.asarray(small)
                raw_full = full
            else:
                raw_full = raw
            out_path = os.path.join(WORK, f"fix6_{name}.png")
            paste_back(raw_full, out_path)
            print(f"[{name}] done in {time.time()-t0:.0f}s -> {out_path}", flush=True)
            return
        if time.time() - t0 > 1200:
            print(f"[{name}] TIMEOUT", flush=True)
            return


for job in JOBS:
    run_one(*job)
print("FIX6_STAGE1_DONE", flush=True)
