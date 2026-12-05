#!/usr/bin/env python3
"""Round 8 mid-anchor generation: solidify the melted RIFE midpoints.

Audit of r7 found the arm swing segments (guri_b<->mid_b) melt at their
RIFE midpoints: fr_0016 (S2/S9, guri_b->mid_b) and fr_0034 (S5/S12,
mid_b->guri_b) have translucent, body-sunk forearms/hands. Round 8's
first-hand repair inserts ONE solid mid anchor per swing type, made by
img2img-cleaning the melted midpoint itself (geometry is already the
true midway pose; only the solidity is missing), then re-interpolates
each half-segment so per-step arm displacement halves.

Sources are the RAW r7 interp frames (704x1024), upscaled to 832x1216
(the kf working size), i2i at denoise ~0.5 with an arm-emphasised
prompt, saved at 832 plus a 704 downscale for the RIFE step.

Usage: kf_fix_r8.py [s2|s5 ...] [--denoise X] [--seedbase N]
Runs ON Studio against the isolated instance :8189.
"""
import json, os, sys, time, urllib.parse, urllib.request, uuid
from PIL import Image

API = "http://127.0.0.1:8189"
CKPT = "prefectiousXLNSFW_v10.safetensors"
ROOT = os.path.expanduser("~/ComfyUI")
WORK = os.path.join(ROOT, "r8_work")
os.makedirs(WORK, exist_ok=True)

HEAD = ("masterpiece, best quality, amazing quality, very aesthetic, absurdres, highres, "
        "ultra-detailed, intricate details, 1girl, solo, adult woman, 20 years old, "
        "completely nude, nude, nipples, detailed nipples, {pussy}, ")
HAIR = "(straight black hair:1.25), (very long black hair:1.3)"
MID = ("long flowing hair, detailed hair strands, glossy hair highlights, "
       "(brown eyes:1.25), beautiful detailed eyes, detailed iris, multiple eye highlights, "
       "large eyes, round eyes, droopy eyes, natural eyelashes, "
       "blush, beautiful detailed face, "
       "youthful face, soft round face, plump cheeks, small nose, fresh dewy skin, "
       "detailed skin texture, smooth glossy skin, glistening skin, soft highlights on skin, "
       "skin color gradient, gradient shading, soft shading, detailed shadows, ")
BODY = "(soft body:1.05), (medium breasts:1.2), curvy hips, slim waist"
TAIL = (", slightly wet skin, subtle body sweat, {scene}, bedroom, indoors, white bed sheets, "
        "natural soft lighting, anime illustration, (anime coloring:1.2), "
        "(very thin lineart:1.2), (lineless coloring:1.2)")
SCENE_CORE = ("full body, from front, sitting on bed, legs spread wide, spread legs, "
              "knees bent, feet on bed, looking at viewer")
REST = ", right arm hanging down beside body, right hand resting on bed beside hip"
ARM = (", (left hand on pussy:1.2), (visible left forearm:1.15), solid opaque forearm, "
       "clearly outlined forearm, elbow bent pointing outward")

NEG = ("worst quality, low quality, lowres, bad anatomy, bad hands, missing fingers, "
       "extra fingers, fewer fingers, text, watermark, logo, signature, jpeg artifacts, "
       "blurry, loli, child, underage, censored, mosaic censoring, bar censor, blur censor, "
       "extra limbs, fused limbs, huge breasts, gigantic breasts, "
       "sex toy, vibrator, dildo, jewel, gemstone, flame, glowing object, "
       "extra hands, extra arms, multiple hands, deformed hand, malformed hand, "
       "deformed arm, malformed arm, arm behind back, hidden hand, missing arm, "
       "hand fused with body, melted hand, "
       "transparent hand, translucent hand, ghost hand, transparent arm, translucent arm, "
       "faded arm, double arm, two forearms, overlapping arms, see-through skin")

JOBS = {
    # name -> (source interp frame, pussy phrase, expression, act, seed)
    "mid_s2": ("fr_0016.png",
               "detailed pussy, open pussy, fingertip inside pussy",
               "biting lower lip, eyes half closed, aroused expression, heavy blush, ",
               ARM + ", forearm descending diagonally across lower belly, wrist resting on inner thigh, "
                     "(fingering:1.15), fingers pressing at pussy entrance, one fingertip half inserted into pussy, "
                     "knuckle bent, upper body leaning slightly forward" + REST,
               20261231),
    "mid_s5": ("fr_0034.png",
               "detailed pussy, spread pussy, open pussy, wet pussy, glistening pussy",
               "aroused expression, lips parted, mouth slightly open, heavy blush, looking at viewer, ",
               ARM + ", forearm diagonally across lower belly, half lifted, wrist resting on inner thigh, "
                     "(fingering:1.1), wet fingertips resting on labia, fingers spread pressing on labia, "
                     "glistening wet fingers, upper body leaning slightly forward" + REST,
               20261251),
}


def build_pos(pussy, expr, act):
    return HEAD.format(pussy=pussy) + HAIR + ", " + MID + expr + BODY + TAIL.format(scene=SCENE_CORE + act)


def workflow(pos, seed, denoise, src_img, prefix):
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": pos, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": NEG, "clip": ["1", 1]}},
        "4": {"class_type": "LoadImage", "inputs": {"image": src_img}},
        "5": {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["1", 2]}},
        "6": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0],
              "negative": ["3", 0], "latent_image": ["5", 0], "seed": seed, "steps": 30,
              "cfg": 6.0, "sampler_name": "dpmpp_2m_sde", "scheduler": "karras",
              "denoise": denoise}},
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": prefix}},
    }


def prep_source(frame_name, tag):
    src = os.path.join(ROOT, "r7_frames2", frame_name)
    im = Image.open(src).convert("RGB")
    assert im.size == (704, 1024), (frame_name, im.size)
    up = im.resize((832, 1216), Image.LANCZOS)
    name = f"r8_src_{tag}.png"
    up.save(os.path.join(ROOT, "input", name))
    print(f"[prep] {frame_name} -> input/{name} (832x1216)", flush=True)
    return name


def run_one(name, denoise, seed):
    frame_name, pussy, expr, act, _ = JOBS[name]
    src_img = prep_source(frame_name, name)
    prefix = f"r8_raw_{name}"
    wf = workflow(build_pos(pussy, expr, act), seed, denoise, src_img, prefix)
    body = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode()
    req = urllib.request.Request(API + "/prompt", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        pid = json.load(r)["prompt_id"]
    print(f"[{name}] queued {pid} seed={seed} denoise={denoise}", flush=True)
    t0 = time.time()
    while True:
        time.sleep(8)
        with urllib.request.urlopen(API + "/history/" + pid) as r:
            hist = json.load(r)
        if pid in hist:
            st = hist[pid].get("status", {})
            if st.get("status_str") == "error":
                print(f"[{name}] ERROR {st}", flush=True)
                return False
            files = []
            for node in hist[pid].get("outputs", {}).values():
                for im in node.get("images", []):
                    files.append(im)
            if not files:
                print(f"[{name}] NO OUTPUT", flush=True)
                return False
            im = files[0]
            url = (API + "/view?filename=" + urllib.parse.quote(im["filename"])
                   + "&subfolder=" + urllib.parse.quote(im.get("subfolder", ""))
                   + "&type=" + im.get("type", "output"))
            out832 = os.path.join(WORK, f"kf8_{name}.png")
            urllib.request.urlretrieve(url, out832)
            got = Image.open(out832).convert("RGB")
            got.resize((704, 1024), Image.LANCZOS).save(os.path.join(WORK, f"kf8_{name}_704.png"))
            print(f"[{name}] done in {time.time()-t0:.0f}s -> {out832} (size {got.size})", flush=True)
            return True
        if time.time() - t0 > 1500:
            print(f"[{name}] TIMEOUT", flush=True)
            return False


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    denoise = 0.52
    seedbase = None
    for a in sys.argv[1:]:
        if a.startswith("--denoise"):
            denoise = float(a.split("=")[1] if "=" in a else sys.argv[sys.argv.index(a) + 1])
        if a.startswith("--seedbase"):
            seedbase = int(a.split("=")[1] if "=" in a else sys.argv[sys.argv.index(a) + 1])
    names = args or ["mid_s2", "mid_s5"]
    for n in names:
        seed = JOBS[n][4] if seedbase is None else seedbase + (0 if n == "mid_s2" else 10)
        run_one(n, denoise, seed)
    print("KF8_DONE")
