#!/usr/bin/env python3
"""Round 6: face-motion post-edit for dance frames (blink / expression).

The r4 failure: the face was a frozen mask while the body danced. This
script edits ONE frame's face: crop around the face, upscale x3, run a
plain-SDXL img2img pass with an expression prompt, downscale, and paste
back with an elliptical feathered mask (outer hair/background stay
original, so it does not read as a pasted mask).

Modes:
  blink     eyes gently closed + gentle smile (a blink inside phrase A)
  open      open-mouth happy smile, eyes open (phrase B)
  blinkopen eyes closed + open-mouth smile (a blink inside phrase B)
  closed    closed-eye happy smile (phrase C)

Usage (ON Studio): face_edit_r6.py <frame.png> <out.png> <cx> <cy> <mode> <seed> [denoise] [cw] [ch]
Runs against :8189 (COMFY_PORT). Crop is staged via ~/ComfyUI/input/r6face/.
"""
import json, os, sys, time, urllib.request
from PIL import Image, ImageDraw, ImageFilter

BASE = "http://127.0.0.1:" + os.environ.get("COMFY_PORT", "8189")
COMFY_IN = os.path.expanduser("~/ComfyUI/input/r6face")
COMFY_OUT = os.path.expanduser("~/ComfyUI/output")

frame_path, out_path = sys.argv[1], sys.argv[2]
cx, cy = float(sys.argv[3]), float(sys.argv[4])
mode = sys.argv[5]
seed = int(sys.argv[6])
denoise = float(sys.argv[7]) if len(sys.argv) > 7 else 0.55
CW = int(sys.argv[8]) if len(sys.argv) > 8 else 280
CH = int(sys.argv[9]) if len(sys.argv) > 9 else 320
UP = 3

BASE_POS = ("masterpiece, best quality, amazing quality, very aesthetic, absurdres, highres, "
            "ultra-detailed, 1girl, solo, adult woman, 20 years old, "
            "(black hair:1.2), medium hair, bangs, see-through bangs, "
            "detailed hair strands, glossy hair highlights, "
            "(brown eyes:1.25), beautiful detailed eyes, detailed iris, multiple eye highlights, "
            "large eyes, round eyes, droopy eyes, natural eyelashes, "
            "youthful face, soft round face, plump cheeks, small nose, fresh dewy skin, "
            "detailed skin texture, smooth glossy skin, soft highlights on skin, soft shading, "
            "blush, beautiful detailed face, close-up of face, head and shoulders, "
            "looking at viewer, anime illustration, (anime coloring:1.2), (very thin lineart:1.2), ")
EXPR = {
    "blink": "eyes closed, gently closed eyes, long eyelashes, gentle smile, small closed smile, relaxed happy expression, ",
    "open": "open mouth, open smile, happy joyful expression, excited, sparkling eyes, eyes open wide, ",
    "blinkopen": "eyes closed, gently closed eyes, long eyelashes, open mouth, open smile, happy joyful expression, ",
    "closed": "closed eyes, smiling eyes, happy closed-eye smile, cheerful grin, small open mouth, joyful expression, ",
}
POS = BASE_POS + EXPR[mode]
NEG = ("worst quality, low quality, lowres, bad anatomy, deformed face, cross-eyed, "
       "different face, different person, changed hairstyle, text, watermark, logo, "
       "signature, jpeg artifacts, blurry, loli, child, underage, censored, "
       "hair over face, hair between eyes, extra fingers, bad hands")

img = Image.open(frame_path).convert("RGB")
W, H = img.size
x0 = int(min(max(cx - CW / 2, 0), W - CW))
y0 = int(min(max(cy - CH / 2, 0), H - CH))
crop = img.crop((x0, y0, x0 + CW, y0 + CH)).resize((CW * UP, CH * UP), Image.LANCZOS)
os.makedirs(COMFY_IN, exist_ok=True)
tag = f"{os.path.splitext(os.path.basename(frame_path))[0]}_{mode}_{seed}"
crop.save(os.path.join(COMFY_IN, tag + ".png"))

wf = {
    "1": {"class_type": "CheckpointLoaderSimple",
          "inputs": {"ckpt_name": "prefectiousXLNSFW_v10.safetensors"}},
    "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": POS}},
    "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": NEG}},
    "5": {"class_type": "LoadImage", "inputs": {"image": f"r6face/{tag}.png"}},
    "7": {"class_type": "VAEEncode", "inputs": {"pixels": ["5", 0], "vae": ["1", 2]}},
    "9": {"class_type": "KSampler", "inputs": {
        "model": ["1", 0], "positive": ["3", 0], "negative": ["4", 0],
        "latent_image": ["7", 0], "seed": seed, "steps": 24, "cfg": 6.0,
        "sampler_name": "dpmpp_2m_sde", "scheduler": "karras", "denoise": denoise}},
    "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["1", 2]}},
    "13": {"class_type": "SaveImage", "inputs": {
        "images": ["10", 0], "filename_prefix": f"r6face/{tag}"}},
}


def post(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def get(path):
    with urllib.request.urlopen(BASE + path) as r:
        return json.loads(r.read())


t0 = time.time()
res = post("/prompt", {"prompt": wf})
if "error" in res:
    print("PROMPT_ERROR:", json.dumps(res)[:1200], flush=True)
    sys.exit(4)
pid = res["prompt_id"]
out_file = None
while True:
    time.sleep(8)
    hist = get(f"/history/{pid}")
    el = int(time.time() - t0)
    if pid in hist:
        entry = hist[pid]
        if entry.get("status", {}).get("status_str") != "success":
            print("STATUS_DETAIL:", json.dumps(entry.get("status"))[:1500], flush=True)
            sys.exit(2)
        for node_out in entry.get("outputs", {}).values():
            for im in node_out.get("images", []):
                out_file = os.path.join(COMFY_OUT, im.get("subfolder", ""), im["filename"])
        break
    if el > 900:
        print("TIMEOUT", flush=True)
        sys.exit(3)
print(f"gen {int(time.time()-t0)}s -> {out_file}", flush=True)

edited = Image.open(out_file).convert("RGB").resize((CW, CH), Image.LANCZOS)
mask = Image.new("L", (CW, CH), 0)
md = ImageDraw.Draw(mask)
md.ellipse([CW * 0.06, CH * 0.04, CW * 0.94, CH * 0.96], fill=255)
mask = mask.filter(ImageFilter.GaussianBlur(10))
img.paste(edited, (x0, y0), mask)
img.save(out_path)
print(f"saved {out_path} crop=({x0},{y0},{CW}x{CH}) mode={mode} seed={seed} denoise={denoise}", flush=True)
