#!/usr/bin/env python3
"""Round 16 keyframes: mass-candidate generation + strict selection.

Same base / same chain mask / same paste-back / same occlusion
discipline as kf_batch_r14.py. What changes in r16:
- The r15 delivery was rejected on the parent's own random-frame
  inspection: hand shapes mutate between frames, fingers and labia
  tangle into one mass, and -- per the user -- the WHOLE arm chain
  (shoulder -> upper arm -> forearm -> hand) is ghostly: the upper
  arm is swallowed by the hair, the forearm barely exists, only the
  hand materialises at the groin.
- So r16 generates MANY candidates per phase (4 seeds x 5 phases = 20,
  plus up to 4 reserve generations, hard cap 24) and only candidates
  that pass full-size visual selection become anchors:
  (1) the full arm chain drawn as one solid, base-density chain, the
      arm in FRONT of the hair/body, never hidden or faded;
  (2) fingers readable as fingers, fingers vs labia distinguishable;
  (3) occlusion discipline (belly never covers the arm);
  (4) the phase's pussy state change actually drawn.
- Prompt deltas vs r14 serve that yield: the HAND clause now demands
  the bare upper arm in front of the long hair and an unbroken outline
  from SHOULDER to wrist; negatives additionally ban hair-over-arm,
  hidden/faded/translucent arms and sleeves. deep/out use the r14
  retry texts (deepR/outR) from the start; the melt negatives apply
  to every job.
Usage: kf_batch_r16.py [name ...]
Runs ON Studio against the isolated instance :8189.
Output: ~/ComfyUI/r13_work/kf_<name>.png (+ raw_<name>.png).
"""
import json, os, sys, time, urllib.request, urllib.parse, uuid
import numpy as np
from PIL import Image
from scipy import ndimage

API = "http://127.0.0.1:8189"
CKPT = "prefectiousXLNSFW_v10.safetensors"
WORK = os.path.expanduser("~/ComfyUI/r13_work")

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
       # r14: occlusion discipline -- the belly must never cover the arm
       "stomach covering arm, belly over forearm, arm behind belly, arm behind stomach, "
       "wrist hidden behind stomach, forearm sinking into belly, arm passing through body, "
       "belly fold over wrist, arm submerged in body, torso covering arm, arm under skin, "
       # r14 retry melt bans, now applied to every job
       "melted hand, dissolving hand, blurry hand, liquid hand, hand melting into body, "
       # r16: arm-chain visibility -- no hair over the arm, no ghost arm, no sleeves
       "arm behind hair, hair covering arm, hair over arm, arm hidden by hair, "
       "arm blending into hair, missing arm, faded arm, translucent arm, transparent arm, "
       "ghost arm, dissolving arm, arm disappearing, sleeve, long sleeve, clothed arm")

# R16 HAND: r14 occlusion discipline + the whole chain in front of the hair.
HAND = (", (her own left arm reaching down from her shoulder:1.25), "
        "(bare upper arm fully visible in front of her long hair:1.25), "
        "upper arm in front of hair, elbow bent at her hip, "
        "(forearm lying flat on top of her lower belly:1.3), "
        "(entire forearm visible in front of her stomach:1.25), "
        "unbroken arm outline from shoulder to wrist, wrist resting on top of belly, "
        "(own hand on pussy:1.3), visible hand, detailed hand, solid hand, "
        "hand reaching between legs")
PHASES = {
    "guri":  ("detailed pussy, spread pussy, open pussy, visible clitoris, swollen clitoris",
              HAND + ", (fingering:1.15), fingertips rubbing clitoris, fingers pressing on clitoris, masturbation" + REST),
    # deep/out use the r14 retry texts from the start (hand solidity / hand presence).
    "deep":  ("detailed pussy, open pussy, fingers inserted in pussy",
              HAND + ", (fingering:1.2), two fingers inserted deep into pussy, fingers inside pussy, knuckles visible, (back of hand facing viewer:1.2), detailed hand, solid hand" + REST),
    "out":   ("detailed pussy, spread pussy, open pussy, wet pussy, glistening pussy",
              HAND + ", (visible hand in front of pussy:1.3), wet fingers just pulled out of pussy, fingertips resting on labia, fingers touching pussy, glistening wet fingers" + REST),
    "kupaa": ("detailed pussy, spread pussy, wide open pussy, gaping pussy, visible inner walls",
              HAND + ", fingers spreading pussy wide open, fingers hooking labia and pulling them apart, showing inside of pussy" + REST),
    "mid":   ("detailed pussy, open pussy, fingertip inside pussy",
              HAND + ", (fingering:1.15), one finger half inserted into pussy, fingertip inside pussy" + REST),
}

# name -> (phase, seed). 4 seeds per phase = 20 candidates; the "5"
# names are reserve generations (seed 20261171), used only for phases
# with zero passes. Hard cap for the round: 24 generations total.
SEEDS = [20261131, 20261141, 20261151, 20261161]
JOBS = {}
for _ph in ("guri", "deep", "out", "kupaa", "mid"):
    for _i, _s in enumerate(SEEDS):
        JOBS[f"r16{_ph}{_i + 1}"] = (_ph, _s)
    JOBS[f"r16{_ph}5"] = (_ph, 20261171)

def build_pos(phase):
    pussy, act = PHASES[phase]
    return HEAD.format(pussy=pussy) + HAIR + ", " + MID + BODY + TAIL.format(scene=SCENE_BASE + act)

def workflow(pos, seed, prefix, neg=NEG):
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": pos, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["1", 1]}},
        "4": {"class_type": "LoadImage", "inputs": {"image": "r13_base.png"}},
        "5": {"class_type": "LoadImage", "inputs": {"image": "r13_mask.png"}},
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
        m = np.asarray(Image.open(os.path.join(WORK, "r13_mask.png")).convert("L")) > 127
        m = ndimage.binary_erosion(m, iterations=3)
        f = ndimage.gaussian_filter(m.astype(np.float32), sigma=1.2)
        _soft = np.clip(f, 0, 1)
    return _soft

def paste_back(raw_path, out_path):
    base = np.asarray(Image.open(os.path.join(WORK, "r13_base.png")).convert("RGB")).astype(np.float32)
    raw = np.asarray(Image.open(raw_path).convert("RGB")).astype(np.float32)
    s = soft_mask()
    band = (s > 0.03) & (s < 0.97)
    if band.any():
        off = np.clip((raw - base)[band].mean(axis=0), -6, 6)
        raw = np.clip(raw - off[None, None, :] * s[..., None], 0, 255)
    out = np.clip(raw * s[..., None] + base * (1 - s[..., None]), 0, 255)
    Image.fromarray(out.astype(np.uint8)).save(out_path)

def run_one(name):
    phase, seed = JOBS[name]
    prefix = f"r16_raw_{name}"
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

names = sys.argv[1:]
if not names:
    print("usage: kf_batch_r16.py <name> [name ...]"); sys.exit(2)
for n in names:
    run_one(n)
print("KF16_DONE")
