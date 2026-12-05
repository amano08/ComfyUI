#!/usr/bin/env python3
"""Round 11: guriR_b remake (slot 14).

Audit E6+F2: r10's guriR_b (from deep_b base, seed 20261341) drifted to
a different rendering flavour (softer/3D-ish face, gaze up-left) AND
its fingertips fuse into one thick mass. Remake the same 'gurid' role
from adopt_mid_b -- the canonical-style majority anchor -- with new
seeds and an added finger-integrity spec. i2i full frame, denoise 0.62.

Usage (ON Studio): kf_fix_r11.py [seed ...]
Runs against :8189. Outputs to ~/ComfyUI/r11_work/cand_guriR_b_<seed>.png
"""
import json, os, sys, time, urllib.parse, urllib.request, uuid
from PIL import Image

API = "http://127.0.0.1:8189"
CKPT = "prefectiousXLNSFW_v10.safetensors"
ROOT = os.path.expanduser("~/ComfyUI")
WORK = os.path.join(ROOT, "r11_work")
os.makedirs(WORK, exist_ok=True)

HEAD = ("masterpiece, best quality, amazing quality, very aesthetic, absurdres, highres, "
        "ultra-detailed, intricate details, 1girl, solo, adult woman, 20 years old, "
        "completely nude, nude, nipples, detailed nipples, "
        "detailed pussy, open pussy, visible clitoris, swollen clitoris, ")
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
ACT = (", moaning expression, mouth open, eyes half closed, eyebrows raised, "
       "pleasure expression, heavy blush, "
       "(right hand on pussy:1.2), (visible right forearm:1.15), solid opaque forearm, "
       "forearm lying flat across lower belly, elbow bent at right side of waist, "
       "wrist resting on inner thigh, "
       "(fingering:1.2), two fingertips pressing firmly around clitoris, "
       "fingers pressing deep, knuckles visible, well-formed hand, five fingers, "
       "natural finger length, separated fingers, "
       "shoulders hunched, upper body leaning forward, "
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
       "long fingers, claw fingers, mitten hand, "
       "transparent hand, translucent hand, ghost hand, transparent arm, translucent arm, "
       "faded arm, double arm, two forearms, overlapping arms, see-through skin, "
       "vertical forearm, forearm descending from above, hidden forearm, wrist only, "
       "left hand on pussy, both hands on pussy, "
       "3d render, cgi, realistic, photorealistic, different face, different person")


def stage():
    src = os.path.join(ROOT, "r10_work", "adopt_mid_b.png")
    im = Image.open(src).convert("RGB")
    assert im.size == (832, 1216), im.size
    im.save(os.path.join(ROOT, "input", "r11_base_midb.png"))
    print("[stage] adopt_mid_b -> input/r11_base_midb.png", flush=True)


def workflow(seed):
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": POS, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": NEG, "clip": ["1", 1]}},
        "4": {"class_type": "LoadImage", "inputs": {"image": "r11_base_midb.png"}},
        "5": {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["1", 2]}},
        "6": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0],
              "negative": ["3", 0], "latent_image": ["5", 0], "seed": seed, "steps": 30,
              "cfg": 6.0, "sampler_name": "dpmpp_2m_sde", "scheduler": "karras",
              "denoise": 0.62}},
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0],
              "filename_prefix": f"r11_raw_guriR_b_{seed}"}},
    }


def run_one(seed):
    body = json.dumps({"prompt": workflow(seed), "client_id": str(uuid.uuid4())}).encode()
    req = urllib.request.Request(API + "/prompt", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        pid = json.load(r)["prompt_id"]
    print(f"[guriR_b seed={seed}] queued {pid}", flush=True)
    t0 = time.time()
    while True:
        time.sleep(8)
        with urllib.request.urlopen(API + "/history/" + pid) as r:
            hist = json.load(r)
        if pid in hist:
            st = hist[pid].get("status", {})
            if st.get("status_str") == "error":
                print(f"[guriR_b seed={seed}] ERROR {st}", flush=True)
                return
            files = []
            for node in hist[pid].get("outputs", {}).values():
                for im in node.get("images", []):
                    files.append(im)
            if not files:
                print(f"[guriR_b seed={seed}] NO OUTPUT", flush=True)
                return
            im = files[0]
            url = (API + "/view?filename=" + urllib.parse.quote(im["filename"])
                   + "&subfolder=" + urllib.parse.quote(im.get("subfolder", ""))
                   + "&type=" + im.get("type", "output"))
            out_path = os.path.join(WORK, f"cand_guriR_b_{seed}.png")
            urllib.request.urlretrieve(url, out_path)
            print(f"[guriR_b seed={seed}] done in {time.time()-t0:.0f}s -> {out_path}", flush=True)
            return
        if time.time() - t0 > 1500:
            print(f"[guriR_b seed={seed}] TIMEOUT", flush=True)
            return


if __name__ == "__main__":
    stage()
    for s in [int(a) for a in sys.argv[1:]] or [20261601]:
        run_one(s)
    print("GURIRB_DONE")
