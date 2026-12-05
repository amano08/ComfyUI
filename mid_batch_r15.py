#!/usr/bin/env python3
"""Round 15: materialise the melted RIFE midpoints of round 14.

Diagnosis (diag_r15.py + sheets): the kf14 ANCHORS are solid (hand-zone
saturation / value / gradient at or above P1 skin levels). The ghost
reading comes from the segment MIDPOINTS: RIFE morphs between anchors
whose hand poses differ a lot (r14 hand-zone consecutive diff mean
6.391, ~2x r13), and the hand dissolves into a translucent smear at
every transition midpoint (worst: deep>kupaa f40, deep>out, mid>out,
guri>out). Same failure class as round 7 -> round 8 repair.

Method (round-8 materialisation, adapted to the A-method): take the
delivered midpoint frame (fixed14, already base-pinned), upscale to
832x1216, re-draw ONLY the chain-mask region with a masked inpaint at
denoise ~0.62 whose prompt describes the halfway hand state (geometry
of the melt is roughly right; only solidity is missing), paste back
onto the midpoint itself with the r13/r14 seam formula. The result is
a solid intermediate anchor M; assembly then interpolates [A,M,B]
at x3 per half, halving the per-step hand travel.

Budget: 7 segments first pass + 1 spare (kupaa_out or a retry) = 8.
Usage: mid_batch_r15.py [seg ...]   (default: all first-pass segs)
Runs ON Studio against the isolated instance :8189.
Output: ~/ComfyUI/r13_work/mid_<seg>.png (+ raw15_<seg>.png).
"""
import json, os, sys, time, urllib.request, urllib.parse, uuid
import numpy as np
from PIL import Image
from scipy import ndimage

API = "http://127.0.0.1:8189"
CKPT = "prefectiousXLNSFW_v10.safetensors"
WORK = os.path.expanduser("~/ComfyUI/r13_work")
INP = os.path.expanduser("~/ComfyUI/input")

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
REST = ", other arm behind back"

NEG = ("worst quality, low quality, lowres, bad anatomy, bad hands, missing fingers, "
       "extra fingers, fewer fingers, text, watermark, logo, signature, jpeg artifacts, "
       "blurry, loli, child, underage, censored, mosaic censoring, bar censor, blur censor, "
       "extra limbs, fused limbs, huge breasts, gigantic breasts, "
       "sex toy, vibrator, dildo, jewel, gemstone, flame, glowing object, "
       "extra hands, extra arms, multiple hands, deformed hand, malformed hand, "
       "disembodied hand, floating hand, arm emerging from stomach, hand growing from belly, "
       # r14 occlusion discipline (kept: never reintroduce belly penetration)
       "stomach covering arm, belly over forearm, arm behind belly, arm behind stomach, "
       "wrist hidden behind stomach, forearm sinking into belly, arm passing through body, "
       "belly fold over wrist, arm submerged in body, torso covering arm, arm under skin, "
       # r15: anti-ghost -- the hand must be opaque, solid, fully rendered
       "translucent hand, transparent hand, ghost hand, see-through hand, semi-transparent hand, "
       "melting hand, dissolving hand, blurry hand, smeared hand, faded hand, pale washed out hand, "
       "double hand, overlapping transparent hands, liquid hand, hand melting into body")

# r14 occlusion-discipline HAND clause, unchanged.
HAND = (", (her own left arm reaching down from her shoulder:1.25), upper arm along her side, "
        "elbow bent at her hip, (forearm lying flat on top of her lower belly:1.3), "
        "(entire forearm visible in front of her stomach:1.25), "
        "unbroken arm outline from elbow to wrist, wrist resting on top of belly, "
        "(own hand on pussy:1.3), visible hand, hand reaching between legs, "
        "(solid opaque hand:1.25), (detailed hand:1.2), sharp hand outline, fully rendered fingers")

# seg -> (fixed14 midpoint frame no, pussy clause, halfway act clause, denoise)
SEGS = {
    "guri_out":   (4,  "detailed pussy, spread pussy, open pussy, visible clitoris",
                   ", fingertips just lifted off clitoris, fingers hovering slightly above pussy, hand halfway raised from pussy, fingers gently curled, wet fingertips", 0.62),
    "out_deep":   (10, "detailed pussy, open pussy, fingers entering pussy",
                   ", (fingering:1.15), fingertips pressing into pussy entrance, two fingers half inserted into pussy, knuckles visible, wet fingers", 0.62),
    "deep_out":   (16, "detailed pussy, open pussy, fingers in pussy",
                   ", (fingering:1.15), two fingers half withdrawn from pussy, fingertips at pussy entrance, wet glistening fingers", 0.62),
    "out_mid":    (22, "detailed pussy, open pussy, fingertip inside pussy",
                   ", one fingertip just entering pussy entrance, fingertip half inserted, other fingers resting on labia", 0.62),
    "mid_out":    (28, "detailed pussy, spread pussy, open pussy, wet pussy, glistening pussy",
                   ", fingertip just pulled out of pussy, fingertip resting on labia, wet fingertip, glistening wet fingers", 0.62),
    "deep_kupaa": (40, "detailed pussy, spread pussy, open pussy, fingers spreading pussy",
                   ", fingers starting to spread pussy open, fingers hooking inner labia and pulling them sideways, pussy half open, fingertips near entrance", 0.70),
    "deep_guri":  (88, "detailed pussy, spread pussy, open pussy, visible clitoris, wet pussy",
                   ", fingers withdrawn from pussy and moving upward, fingertips resting above pussy near clitoris, wet fingers", 0.62),
    "kupaa_out":  (52, "detailed pussy, spread pussy, open pussy, wet pussy",
                   ", fingers relaxing their pull on labia, pussy still half open, fingers resting on labia, wet fingers", 0.62),
}
FIRST_PASS = ["guri_out", "out_deep", "deep_out", "out_mid", "mid_out", "deep_kupaa", "deep_guri"]

def build_pos(pussy, act):
    return HEAD.format(pussy=pussy) + HAIR + ", " + MID + BODY + TAIL.format(scene=SCENE_BASE + HAND + act + REST)

def workflow(pos, seed, prefix, base_img, denoise):
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": pos, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": NEG, "clip": ["1", 1]}},
        "4": {"class_type": "LoadImage", "inputs": {"image": base_img}},
        "5": {"class_type": "LoadImage", "inputs": {"image": "r13_mask.png"}},
        "6": {"class_type": "ImageToMask", "inputs": {"image": ["5", 0], "channel": "red"}},
        "7": {"class_type": "VAEEncodeForInpaint", "inputs": {"pixels": ["4", 0], "vae": ["1", 2],
              "mask": ["6", 0], "grow_mask_by": 6}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0],
              "negative": ["3", 0], "latent_image": ["7", 0], "seed": seed, "steps": 30,
              "cfg": 6.0, "sampler_name": "dpmpp_2m_sde", "scheduler": "karras", "denoise": denoise}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["1", 2]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": prefix}},
    }

_soft = None
def soft_mask():
    global _soft
    if _soft is None:
        m = np.asarray(Image.open(os.path.join(WORK, "r13_mask.png")).convert("L")) > 127
        m = ndimage.binary_erosion(m, iterations=3)
        f = ndimage.gaussian_filter(m.astype(np.float32), sigma=1.2)
        _soft = np.clip(f, 0, 1)
    return _soft

def paste_back(raw_path, base832_path, out_path):
    base = np.asarray(Image.open(base832_path).convert("RGB")).astype(np.float32)
    raw = np.asarray(Image.open(raw_path).convert("RGB")).astype(np.float32)
    s = soft_mask()
    band = (s > 0.03) & (s < 0.97)
    if band.any():
        off = np.clip((raw - base)[band].mean(axis=0), -6, 6)
        raw = np.clip(raw - off[None, None, :] * s[..., None], 0, 255)
    out = np.clip(raw * s[..., None] + base * (1 - s[..., None]), 0, 255)
    Image.fromarray(out.astype(np.uint8)).save(out_path)

def run_one(seg, seed=20261131):
    fno, pussy, act, denoise = SEGS[seg]
    src = os.path.join(WORK, "fixed14", f"f{fno:04d}.png")
    if not os.path.exists(src):
        print(f"[{seg}] MISSING SOURCE {src}", flush=True); return False
    midbase = os.path.join(WORK, f"midbase_{seg}.png")
    Image.open(src).convert("RGB").resize((832, 1216), Image.LANCZOS).save(midbase)
    Image.open(src).convert("RGB").resize((832, 1216), Image.LANCZOS).save(
        os.path.join(INP, f"r15_midbase_{seg}.png"))
    prefix = f"r15_raw_{seg}"
    wf = workflow(build_pos(pussy, act), seed, prefix, f"r15_midbase_{seg}.png", denoise)
    body = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode()
    req = urllib.request.Request(API + "/prompt", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        pid = json.load(r)["prompt_id"]
    print(f"[{seg}] queued {pid} midframe=f{fno:04d} denoise={denoise} seed={seed}", flush=True)
    t0 = time.time()
    while True:
        time.sleep(8)
        with urllib.request.urlopen(API + "/history/" + pid) as r:
            hist = json.load(r)
        if pid in hist:
            st = hist[pid].get("status", {})
            if st.get("status_str") == "error":
                print(f"[{seg}] ERROR {st}", flush=True); return False
            files = []
            for node in hist[pid].get("outputs", {}).values():
                for im in node.get("images", []):
                    files.append(im)
            if not files:
                print(f"[{seg}] NO OUTPUT", flush=True); return False
            im = files[0]
            url = (API + "/view?filename=" + urllib.parse.quote(im["filename"])
                   + "&subfolder=" + urllib.parse.quote(im.get("subfolder", ""))
                   + "&type=" + im.get("type", "output"))
            raw_path = os.path.join(WORK, f"raw15_{seg}.png")
            urllib.request.urlretrieve(url, raw_path)
            out_path = os.path.join(WORK, f"mid_{seg}.png")
            paste_back(raw_path, midbase, out_path)
            print(f"[{seg}] done in {time.time()-t0:.0f}s -> {out_path}", flush=True)
            return True
        if time.time() - t0 > 1200:
            print(f"[{seg}] TIMEOUT", flush=True); return False

names = sys.argv[1:] or FIRST_PASS
for n in names:
    run_one(n)
print("MID_DONE")
