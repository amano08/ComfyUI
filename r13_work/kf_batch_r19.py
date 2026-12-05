#!/usr/bin/env python3
"""Round 19 keyframes: FULL-FRAME generation + pose guidance.

Round 18's measured conclusion: pose guidance does NOT work inside
inpaint -- with the base's thighs pinned at the mask edge, the model
resolves the overlap as "thigh in front" and overwrites the
skeleton's forearm segment (yield 1/24). Guidance only bites in
full-frame generation (dance r4/r6: arms never vanished, drawn
solid). So r19 drops the mask / pixel-lock entirely:

  i2i from P1 (r13_base.png) at denoise DENOISE (env, default 0.62,
  inside the mandated 0.55-0.70 band) + per-phase OpenPose skeleton
  (r18 poses: new arm route -- down the side, elbow LOW beside the
  hip, wrist below the groin, hand reaching up from below) via
  ControlNetApplyAdvanced at strength CN_STRENGTH (env, default 1.0).

Prompts are r18's verbatim (HEAD/HAIR/MID/BODY/TAIL/HAND/PHASES/NEG):
the HAND phrase describes the side-descent + sheet route, the NEG
bans the old belly route and every ghost/translucent arm failure.

Selection adds criterion 4 (identity/style consistency vs P1 and
across adopted anchors -- the r7-r12 drift filter) and 5 (room
layout must not contradict P1). No paste-back: the candidate IS the
raw full-frame output.

Usage: kf_batch_r19.py [name ...]
Runs ON Studio against the isolated instance :8189.
Output: ~/ComfyUI/r13_work/kf_<name>.png.
"""
import json, os, sys, time, urllib.request, urllib.parse, uuid
from PIL import Image

API = "http://127.0.0.1:8189"
CKPT = "prefectiousXLNSFW_v10.safetensors"
CN_MODEL = "cn-openpose-sdxl-xinsir.safetensors"
CN_STRENGTH = float(os.environ.get("CN_STRENGTH", "1.0"))
DENOISE = float(os.environ.get("DENOISE", "0.62"))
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
       "stomach covering arm, belly over forearm, arm behind belly, arm behind stomach, "
       "wrist hidden behind stomach, forearm sinking into belly, arm passing through body, "
       "belly fold over wrist, arm submerged in body, torso covering arm, arm under skin, "
       "melted hand, dissolving hand, blurry hand, liquid hand, hand melting into body, "
       "arm behind hair, hair covering arm, hair over arm, arm hidden by hair, "
       "arm blending into hair, missing arm, faded arm, translucent arm, transparent arm, "
       "ghost arm, dissolving arm, arm disappearing, sleeve, long sleeve, clothed arm, "
       "forearm on belly, forearm across belly, arm across stomach, forearm touching belly, "
       "hand on belly, wrist on belly, forearm resting on stomach, arm over belly")

HAND = (", (her own left arm reaching down along her side:1.25), "
        "(bare upper arm fully visible in front of her long hair:1.25), "
        "upper arm in front of hair, elbow bent low beside her hip, "
        "(forearm lying on the white bed sheet below her belly:1.3), "
        "(forearm over the bed sheets, not touching her belly:1.25), "
        "forearm casting a soft shadow on the sheet, "
        "unbroken arm outline from shoulder to wrist, "
        "(own hand on pussy:1.3), hand reaching up from below between her legs, "
        "visible hand, detailed hand, solid hand")
PHASES = {
    "guri":  ("detailed pussy, spread pussy, open pussy, visible clitoris, swollen clitoris",
              HAND + ", (fingering:1.15), fingertips rubbing clitoris, fingers pressing on clitoris, masturbation" + REST),
    "deep":  ("detailed pussy, open pussy, fingers inserted in pussy",
              HAND + ", (fingering:1.2), two fingers inserted deep into pussy, fingers inside pussy, knuckles visible, (back of hand facing viewer:1.2), detailed hand, solid hand" + REST),
    "out":   ("detailed pussy, spread pussy, open pussy, wet pussy, glistening pussy",
              HAND + ", (visible hand in front of pussy:1.3), wet fingers just pulled out of pussy, fingertips resting on labia, fingers touching pussy, glistening wet fingers" + REST),
    "kupaa": ("detailed pussy, spread pussy, wide open pussy, gaping pussy, visible inner walls",
              HAND + ", fingers spreading pussy wide open, fingers hooking labia and pulling them apart, showing inside of pussy" + REST),
    "mid":   ("detailed pussy, open pussy, fingertip inside pussy",
              HAND + ", (fingering:1.15), one finger half inserted into pussy, fingertip inside pussy" + REST),
}

SEEDS = [20261131, 20261141, 20261151, 20261161, 20261171]
JOBS = {}
for _ph in ("guri", "deep", "out", "kupaa", "mid"):
    for _i, _s in enumerate(SEEDS):
        JOBS[f"r19{_ph}{_i + 1}"] = (_ph, _s)

def build_pos(phase):
    pussy, act = PHASES[phase]
    return HEAD.format(pussy=pussy) + HAIR + ", " + MID + BODY + TAIL.format(scene=SCENE_BASE + act)

def workflow(pos, seed, prefix, phase, neg=NEG):
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": pos, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["1", 1]}},
        "4": {"class_type": "LoadImage", "inputs": {"image": "r13_base.png"}},
        "5": {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["1", 2]}},
        "20": {"class_type": "ControlNetLoader", "inputs": {"control_net_name": CN_MODEL}},
        "21": {"class_type": "LoadImage", "inputs": {"image": f"r18poses/pose_{phase}.png"}},
        "22": {"class_type": "ControlNetApplyAdvanced", "inputs": {
              "positive": ["2", 0], "negative": ["3", 0], "control_net": ["20", 0],
              "image": ["21", 0], "strength": CN_STRENGTH,
              "start_percent": 0.0, "end_percent": 1.0}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["22", 0],
              "negative": ["22", 1], "latent_image": ["5", 0], "seed": seed, "steps": 30,
              "cfg": 6.0, "sampler_name": "dpmpp_2m_sde", "scheduler": "karras",
              "denoise": DENOISE}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["1", 2]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": prefix}},
    }

def run_one(name):
    phase, seed = JOBS[name]
    prefix = f"r19_raw_{name}"
    wf = workflow(build_pos(phase), seed, prefix, phase)
    body = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode()
    req = urllib.request.Request(API + "/prompt", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            resp = json.load(r)
    except urllib.error.HTTPError as e:
        print(f"[{name}] HTTPError {e.code}: {e.read()[:600]}", flush=True)
        return
    if "error" in resp:
        print(f"[{name}] PROMPT_ERROR {json.dumps(resp)[:800]}", flush=True)
        return
    pid = resp["prompt_id"]
    print(f"[{name}] queued {pid} phase={phase} seed={seed} cn={CN_STRENGTH} denoise={DENOISE}", flush=True)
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
            out_path = os.path.join(WORK, f"kf_{name}.png")
            urllib.request.urlretrieve(url, out_path)
            print(f"[{name}] done in {time.time()-t0:.0f}s -> {out_path} size={Image.open(out_path).size}", flush=True)
            return
        if time.time() - t0 > 1200:
            print(f"[{name}] TIMEOUT", flush=True)
            return

names = sys.argv[1:]
if not names:
    print("usage: kf_batch_r19.py <name> [name ...]"); sys.exit(2)
for n in names:
    run_one(n)
print("KF19_DONE")
