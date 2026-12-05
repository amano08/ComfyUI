#!/usr/bin/env python3
"""Round 6: single-frame replacement for dance frames that fail QA
(missing arm / crushed hand). Two strategies, chosen by --strategy:
  still : img2img from the source still with that frame's pose (CN on),
          plain SDXL (no AnimateDiff) -- strongest pose correction.
  self  : img2img from the bad frame itself with its pose (CN on),
          lower denoise -- keeps scene continuity, lighter touch.
Output is saved under prefix fix_r6_f<idx>_<strategy> in ComfyUI output.

Usage: fix_frame_r6.py <frame_idx> <seed> <denoise> <cn> <strategy> [src_or_frame]
  src_or_frame: input/ path of the anchor image (still mode: the source
  still; self mode: the bad frame copied into input/).
Runs ON Studio against :8189 (COMFY_PORT).
"""
import json, os, sys, time, urllib.request

BASE = "http://127.0.0.1:" + os.environ.get("COMFY_PORT", "8189")
idx = int(sys.argv[1])
seed = int(sys.argv[2])
denoise = float(sys.argv[3])
cn_strength = float(sys.argv[4])
strategy = sys.argv[5] if len(sys.argv) > 5 else "still"
anchor = sys.argv[6] if len(sys.argv) > 6 else "haru_stand_src.png"
W, H = 832, 1216
CN_MODEL = "cn-openpose-sdxl-xinsir.safetensors"

HEAD = ("masterpiece, best quality, amazing quality, very aesthetic, absurdres, highres, "
        "ultra-detailed, intricate details, 1girl, solo, adult woman, 20 years old, "
        "completely nude, nude, nipples, detailed nipples, detailed pussy, ")
HAIR = "(black hair:1.2), medium hair, bangs, see-through bangs"
EYES = "large eyes, round eyes, droopy eyes, natural eyelashes"
FACE = "youthful face, soft round face, plump cheeks, small nose, fresh dewy skin"
MID = ("detailed hair strands, glossy hair highlights, "
       "(brown eyes:1.25), beautiful detailed eyes, detailed iris, multiple eye highlights, "
       + EYES + ", gentle smile, blush, beautiful detailed face, " + FACE + ", "
       "detailed skin texture, smooth glossy skin, glistening skin, soft highlights on skin, "
       "skin color gradient, gradient shading, soft shading, detailed shadows, ")
BODY = "(soft body:1.05), (medium breasts:1.2), curvy hips, slim waist"
SCENE = ("full body, standing, from front, dancing pose, one arm raised, other arm out to the side, "
         "legs straight, feet apart, looking at viewer, gentle smile, plain background, "
         "simple background, solid color background, indoors")
TAIL = (", slightly wet skin, subtle body sweat, " + SCENE + ", "
        "natural soft lighting, anime illustration, (anime coloring:1.2), (very thin lineart:1.2), "
        "(lineless coloring:1.2)")
MOTION = ", dancing, swaying hips, waving hand, rhythmic body movement, hair swaying, blinking"
POS = HEAD + HAIR + ", " + MID + BODY + TAIL + MOTION
NEG = ("worst quality, low quality, lowres, bad anatomy, bad hands, missing fingers, extra fingers, "
       "fewer fingers, text, watermark, logo, signature, jpeg artifacts, blurry, "
       "loli, child, underage, censored, mosaic censoring, bar censor, blur censor, "
       "huge breasts, gigantic breasts, hair over face, hair between eyes, "
       "extra limbs, fused limbs, sitting, kneeling, cropped, out of frame")

wf = {
    "1": {"class_type": "CheckpointLoaderSimple",
          "inputs": {"ckpt_name": "prefectiousXLNSFW_v10.safetensors"}},
    "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": POS}},
    "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": NEG}},
    "80": {"class_type": "ControlNetLoader", "inputs": {"control_net_name": CN_MODEL}},
    "100": {"class_type": "LoadImage", "inputs": {"image": f"r6poses/pose_{idx:02d}.png"}},
    "81": {"class_type": "ControlNetApplyAdvanced", "inputs": {
        "positive": ["3", 0], "negative": ["4", 0], "control_net": ["80", 0],
        "image": ["100", 0], "strength": cn_strength,
        "start_percent": 0.0, "end_percent": 1.0}},
    "5": {"class_type": "LoadImage", "inputs": {"image": anchor}},
    "6": {"class_type": "ImageScale", "inputs": {
        "image": ["5", 0], "width": W, "height": H,
        "upscale_method": "lanczos", "crop": "center"}},
    "7": {"class_type": "VAEEncode", "inputs": {"pixels": ["6", 0], "vae": ["1", 2]}},
    "9": {"class_type": "KSampler", "inputs": {
        "model": ["1", 0], "positive": ["81", 0], "negative": ["81", 1],
        "latent_image": ["7", 0], "seed": seed, "steps": 24, "cfg": 6.0,
        "sampler_name": "dpmpp_2m_sde", "scheduler": "karras", "denoise": denoise}},
    "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["1", 2]}},
    "13": {"class_type": "SaveImage", "inputs": {
        "images": ["10", 0], "filename_prefix": f"fix_r6_f{idx:02d}_{strategy}"}},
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
    print("PROMPT_ERROR:", json.dumps(res)[:1500], flush=True)
    sys.exit(4)
pid = res["prompt_id"]
print(f"queued fix frame={idx} strategy={strategy} seed={seed} denoise={denoise} cn={cn_strength} pid={pid}", flush=True)
while True:
    time.sleep(10)
    hist = get(f"/history/{pid}")
    el = int(time.time() - t0)
    if pid in hist:
        entry = hist[pid]
        status = entry.get("status", {})
        print(f"done in {el}s status={status.get('status_str')}", flush=True)
        outs = []
        for nid, node_out in entry.get("outputs", {}).items():
            for img in node_out.get("images", []):
                outs.append(img["filename"])
        print("outputs:", json.dumps(outs), flush=True)
        if status.get("status_str") != "success":
            print("STATUS_DETAIL:", json.dumps(status)[:2000], flush=True)
            sys.exit(2)
        break
    if el > 1200:
        print("TIMEOUT", flush=True)
        sys.exit(3)
print(f"TOTAL {int(time.time()-t0)}s", flush=True)
