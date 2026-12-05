#!/usr/bin/env python3
"""Round 11: kupaa anchor hand repair via masked inpaint (832x1216).

Audit F1: adopt_kupaa_c's hand has a thumb protruding sideways (reads
as an extra digit) and long claw-like fingers on both sides of the
labia. Regenerate ONLY the hand zone (mask over the hand + wrist
junction, forearm above the mask stays original so the round-10 arm
geometry -- her right forearm crossing the belly from screen-left --
is preserved).

Usage (ON Studio): hand_fix_r11.py <seed> [seed2 ...]
Runs against :8189. Outputs to ~/ComfyUI/r11_work/cand_kupaa_hand_<seed>.png
"""
import json, os, sys, time, urllib.parse, urllib.request, uuid
from PIL import Image, ImageDraw

API = "http://127.0.0.1:8189"
CKPT = "prefectiousXLNSFW_v10.safetensors"
ROOT = os.path.expanduser("~/ComfyUI")
WORK = os.path.join(ROOT, "r11_work")
os.makedirs(WORK, exist_ok=True)
SRC = os.path.join(ROOT, "r10_work", "adopt_kupaa_c.png")

HEAD = ("masterpiece, best quality, amazing quality, very aesthetic, absurdres, highres, "
        "ultra-detailed, intricate details, 1girl, solo, adult woman, 20 years old, "
        "completely nude, nude, nipples, detailed nipples, detailed pussy, spread pussy, open pussy, ")
HAIR = "(straight black hair:1.25), (very long black hair:1.3)"
MID = ("long flowing hair, detailed hair strands, glossy hair highlights, "
       "(brown eyes:1.25), beautiful detailed eyes, detailed iris, multiple eye highlights, "
       "large eyes, round eyes, droopy eyes, natural eyelashes, "
       "blush, beautiful detailed face, "
       "youthful face, soft round face, plump cheeks, small nose, fresh dewy skin, "
       "detailed skin texture, smooth glossy skin, glistening skin, soft highlights on skin, "
       "skin color gradient, gradient shading, soft shading, detailed shadows, ")
BODY = "(soft body:1.05), (medium breasts:1.2), curvy hips, slim waist"
TAIL = (", slightly wet skin, subtle body sweat, full body, from front, sitting on bed, "
        "legs spread wide, spread legs, knees bent, feet on bed, looking at viewer, "
        "bedroom, indoors, white bed sheets, natural soft lighting, anime illustration, "
        "(anime coloring:1.2), (very thin lineart:1.2), (lineless coloring:1.2)")
ACT = (", excited smile, aroused expression, heavy blush, "
       "(right hand spreading pussy:1.25), (visible right forearm:1.15), solid opaque forearm, "
       "forearm lying flat across lower belly, elbow bent at right side of waist, "
       "wrist resting on inner thigh, "
       "(spreading pussy with fingers:1.2), two fingers pulling labia apart, "
       "one finger on each side of labia, thumb resting on inner thigh, "
       "well-formed hand, five fingers, natural finger length, slender fingers, "
       "left arm hanging down beside body, left hand resting on bed beside hip")
POS = HEAD + HAIR + ", " + MID + BODY + TAIL + ACT

NEG = ("worst quality, low quality, lowres, bad anatomy, bad hands, missing fingers, "
       "extra fingers, fewer fingers, text, watermark, logo, signature, jpeg artifacts, "
       "blurry, loli, child, underage, censored, mosaic censoring, bar censor, blur censor, "
       "extra limbs, fused limbs, huge breasts, gigantic breasts, "
       "sex toy, vibrator, dildo, jewel, gemstone, flame, glowing object, "
       "extra hands, extra arms, multiple hands, deformed hand, malformed hand, "
       "deformed arm, malformed arm, arm behind back, hidden hand, missing arm, "
       "hand fused with body, melted hand, fused fingers, merged fingers, "
       "long fingers, claw fingers, extra thumb, horizontal thumb, splayed thumb, "
       "six fingers, four fingers, fingerless, mitten hand, "
       "transparent hand, translucent hand, ghost hand, transparent arm, translucent arm, "
       "faded arm, double arm, two forearms, overlapping arms, see-through skin, "
       "vertical forearm, forearm descending from above, hidden forearm, wrist only, "
       "left hand on pussy, both hands on pussy")

# hand zone mask at 832x1216: covers hand + wrist junction, spares the
# belly-crossing forearm above y=540
MASK_BOX = (300, 540, 612, 905)


def stage():
    im = Image.open(SRC).convert("RGB")
    assert im.size == (832, 1216), im.size
    im.save(os.path.join(ROOT, "input", "r11_kupaa_src.png"))
    m = Image.new("L", im.size, 0)
    d = ImageDraw.Draw(m)
    d.rounded_rectangle(MASK_BOX, radius=40, fill=255)
    m.save(os.path.join(ROOT, "input", "r11_kupaa_mask.png"))
    print("[stage] src+mask staged", flush=True)


def workflow(seed):
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": POS, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": NEG, "clip": ["1", 1]}},
        "4": {"class_type": "LoadImage", "inputs": {"image": "r11_kupaa_src.png"}},
        "5": {"class_type": "LoadImageMask", "inputs": {"image": "r11_kupaa_mask.png",
              "channel": "red"}},
        "6": {"class_type": "VAEEncodeForInpaint", "inputs": {
            "pixels": ["4", 0], "vae": ["1", 2], "mask": ["5", 0], "grow_mask_by": 8}},
        "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0],
              "negative": ["3", 0], "latent_image": ["6", 0], "seed": seed, "steps": 30,
              "cfg": 6.0, "sampler_name": "dpmpp_2m_sde", "scheduler": "karras",
              "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["1", 2]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0],
              "filename_prefix": f"r11_raw_kupaa_hand_{seed}"}},
    }


def run_one(seed):
    body = json.dumps({"prompt": workflow(seed), "client_id": str(uuid.uuid4())}).encode()
    req = urllib.request.Request(API + "/prompt", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        pid = json.load(r)["prompt_id"]
    print(f"[kupaa_hand seed={seed}] queued {pid}", flush=True)
    t0 = time.time()
    while True:
        time.sleep(8)
        with urllib.request.urlopen(API + "/history/" + pid) as r:
            hist = json.load(r)
        if pid in hist:
            st = hist[pid].get("status", {})
            if st.get("status_str") == "error":
                print(f"[kupaa_hand seed={seed}] ERROR {st}", flush=True)
                return
            files = []
            for node in hist[pid].get("outputs", {}).values():
                for im in node.get("images", []):
                    files.append(im)
            if not files:
                print(f"[kupaa_hand seed={seed}] NO OUTPUT", flush=True)
                return
            im = files[0]
            url = (API + "/view?filename=" + urllib.parse.quote(im["filename"])
                   + "&subfolder=" + urllib.parse.quote(im.get("subfolder", ""))
                   + "&type=" + im.get("type", "output"))
            out_path = os.path.join(WORK, f"cand_kupaa_hand_{seed}.png")
            urllib.request.urlretrieve(url, out_path)
            print(f"[kupaa_hand seed={seed}] done in {time.time()-t0:.0f}s -> {out_path}", flush=True)
            return
        if time.time() - t0 > 1500:
            print(f"[kupaa_hand seed={seed}] TIMEOUT", flush=True)
            return


if __name__ == "__main__":
    stage()
    for s in [int(a) for a in sys.argv[1:]] or [20261501]:
        run_one(s)
    print("HANDFIX_DONE")
