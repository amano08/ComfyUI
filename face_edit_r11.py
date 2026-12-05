#!/usr/bin/env python3
"""Round 11: phase-expression face edits on the r10 anchors (832x1216).

Same proven mechanics as face_edit_r6s.py (tight crop, x3 upscale, plain
img2img, elliptical feather paste-back; clothing-hallucination negatives
kept), but the crop/expressions target the P1-lineage anchors and the
round-7 designed expression arc:
  guri -> lips parted, aroused, relaxed brows
  out  -> open mouth, panting
  mid  -> biting lower lip, eyes half closed
  deep -> open mouth, eyes half closed, eyebrows raised
The r10 anchors all carry a worried/stern closed-mouth face because the
full-frame i2i preserved the base faces; a face-local pass at higher
denoise is the lever round 7's conclusion pointed at.

Usage (ON Studio): face_edit_r11.py <anchor_png> <out_png> <mode> <seed> [denoise]
Runs against :8189.
"""
import json, os, sys, time, urllib.request
from PIL import Image, ImageDraw, ImageFilter

BASE = "http://127.0.0.1:8189"
COMFY_IN = os.path.expanduser("~/ComfyUI/input/r11face")
COMFY_OUT = os.path.expanduser("~/ComfyUI/output")

anchor_path, out_path = sys.argv[1], sys.argv[2]
mode = sys.argv[3]
seed = int(sys.argv[4])
denoise = float(sys.argv[5]) if len(sys.argv) > 5 else 0.62
CX, CY, CW, CH, UP = 428, 245, 320, 300, 3

BASE_POS = ("masterpiece, best quality, amazing quality, very aesthetic, absurdres, highres, "
            "ultra-detailed, 1girl, solo, adult woman, 20 years old, completely nude, nude, bare skin, "
            "(straight black hair:1.25), (very long black hair:1.3), long flowing hair, "
            "detailed hair strands, glossy hair highlights, see-through bangs, bangs, "
            "(brown eyes:1.25), beautiful detailed eyes, detailed iris, multiple eye highlights, "
            "large eyes, round eyes, droopy eyes, natural eyelashes, "
            "blush, heavy blush, beautiful detailed face, "
            "youthful face, soft round face, plump cheeks, small nose, fresh dewy skin, "
            "detailed skin texture, smooth glossy skin, soft highlights on skin, soft shading, "
            "close-up of face, head and shoulders, looking at viewer, "
            "anime illustration, (anime coloring:1.2), (very thin lineart:1.2), (lineless coloring:1.2), ")
EXPR = {
    "guri": "(lips parted:1.35), mouth slightly open, (aroused expression:1.2), eyes half closed, relaxed eyebrows, pleasure expression, ",
    "out": "(open mouth:1.35), (panting:1.25), heavy breathing, aroused expression, eyes half closed, relaxed eyebrows, flushed face, ",
    "mid": "(biting lower lip:1.4), lip bite, (eyes half closed:1.3), aroused expression, eyebrows slightly raised, pleasure expression, ",
    "deep": "(open mouth:1.4), (eyes half closed:1.3), (eyebrows raised:1.2), moaning expression, panting, aroused expression, ",
}
POS = BASE_POS + EXPR[mode]
NEG = ("worst quality, low quality, lowres, bad anatomy, deformed face, cross-eyed, "
       "different face, different person, changed hairstyle, text, watermark, logo, "
       "signature, jpeg artifacts, blurry, loli, child, underage, censored, clothes, clothing, "
       "bikini, swimsuit, bra, lingerie, wearing clothes, covered nipples, clothing straps, "
       "hair over face, hair between eyes, extra fingers, bad hands, "
       "worried expression, furrowed brows, frown, angry expression, closed mouth")
if mode == "mid":
    NEG += ", open mouth, wide open mouth"
if mode in ("guri", "out", "deep"):
    NEG = NEG.replace(", closed mouth", "")

img = Image.open(anchor_path).convert("RGB")
W, H = img.size
assert (W, H) == (832, 1216), (W, H)
x0 = int(min(max(CX - CW / 2, 0), W - CW))
y0 = int(min(max(CY - CH / 2, 0), H - CH))
crop = img.crop((x0, y0, x0 + CW, y0 + CH)).resize((CW * UP, CH * UP), Image.LANCZOS)
os.makedirs(COMFY_IN, exist_ok=True)
tag = f"{os.path.splitext(os.path.basename(anchor_path))[0]}_{mode}_{seed}"
crop.save(os.path.join(COMFY_IN, tag + ".png"))

wf = {
    "1": {"class_type": "CheckpointLoaderSimple",
          "inputs": {"ckpt_name": "prefectiousXLNSFW_v10.safetensors"}},
    "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": POS}},
    "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": NEG}},
    "5": {"class_type": "LoadImage", "inputs": {"image": f"r11face/{tag}.png"}},
    "7": {"class_type": "VAEEncode", "inputs": {"pixels": ["5", 0], "vae": ["1", 2]}},
    "9": {"class_type": "KSampler", "inputs": {
        "model": ["1", 0], "positive": ["3", 0], "negative": ["4", 0],
        "latent_image": ["7", 0], "seed": seed, "steps": 26, "cfg": 6.0,
        "sampler_name": "dpmpp_2m_sde", "scheduler": "karras", "denoise": denoise}},
    "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["1", 2]}},
    "13": {"class_type": "SaveImage", "inputs": {
        "images": ["10", 0], "filename_prefix": f"r11face/{tag}"}},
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
    time.sleep(6)
    hist = get(f"/history/{pid}")
    if pid in hist:
        entry = hist[pid]
        if entry.get("status", {}).get("status_str") != "success":
            print("STATUS_DETAIL:", json.dumps(entry.get("status"))[:1500], flush=True)
            sys.exit(2)
        for node_out in entry.get("outputs", {}).values():
            for im in node_out.get("images", []):
                out_file = os.path.join(COMFY_OUT, im.get("subfolder", ""), im["filename"])
        break
    if time.time() - t0 > 900:
        print("TIMEOUT", flush=True)
        sys.exit(3)
print(f"gen {int(time.time()-t0)}s -> {out_file}", flush=True)

edited = Image.open(out_file).convert("RGB").resize((CW, CH), Image.LANCZOS)
mask = Image.new("L", (CW, CH), 0)
md = ImageDraw.Draw(mask)
md.ellipse([CW * 0.05, CH * 0.03, CW * 0.95, CH * 0.97], fill=255)
mask = mask.filter(ImageFilter.GaussianBlur(12))
img.paste(edited, (x0, y0), mask)
img.save(out_path)
# before/after face comparison for audit
cmp_img = Image.new("RGB", (CW * 2 + 8, CH), (24, 24, 24))
cmp_img.paste(img.crop((x0, y0, x0 + CW, y0 + CH)), (0, 0))
orig = Image.open(anchor_path).convert("RGB").crop((x0, y0, x0 + CW, y0 + CH))
cmp2 = Image.new("RGB", (CW * 2 + 8, CH), (24, 24, 24))
cmp2.paste(orig, (0, 0)); cmp2.paste(edited, (CW + 8, 0))
cmp2.save(out_path.replace(".png", "_facecmp.png"))
print(f"saved {out_path} crop=({x0},{y0},{CW}x{CH}) mode={mode} seed={seed} denoise={denoise}", flush=True)
