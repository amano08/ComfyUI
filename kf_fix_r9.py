#!/usr/bin/env python3
"""Round 9 midpoint solidification (the round-8 repair, applied twice).

Attempt-1 audit found two melted midpoints in the exchange episode:
  S2_f3  (E1 -> E3C, retire travel): the hand smears into a translucent
         ghost over the groin instead of sliding down onto the thigh.
  S13_f3 (E3C -> E1, A forward travel): the hand is simply absent
         mid-travel between the thigh park and the groin.
Both are fixed the round-8 way: img2img-clean the melted frame itself
(its geometry is the true midway composition) into a solid mid anchor,
then re-interpolate the segment as [A, M, B] x3. S5 (B forward travel)
is the mirror journey of S13, so its mid anchor is the horizontal
flip of mid_S13 (created by the splice step, no extra generation).

Usage: kf_fix_r9.py [mid_S2|mid_S13 ...]
Runs ON Studio against the isolated instance :8189.
"""
import json, os, sys, time, urllib.parse, urllib.request, uuid
from PIL import Image

API = "http://127.0.0.1:8189"
CKPT = "prefectiousXLNSFW_v10.safetensors"
ROOT = os.path.expanduser("~/ComfyUI")
WORK = os.path.join(ROOT, "r9_work")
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
REST_B = ", right arm hanging down beside body, right hand resting on bed beside hip"
EXPR = "aroused expression, lips parted, mouth slightly open, heavy blush, looking at viewer, "

NEG = ("worst quality, low quality, lowres, bad anatomy, bad hands, missing fingers, "
       "extra fingers, fewer fingers, text, watermark, logo, signature, jpeg artifacts, "
       "blurry, loli, child, underage, censored, mosaic censoring, bar censor, blur censor, "
       "extra limbs, fused limbs, huge breasts, gigantic breasts, "
       "sex toy, vibrator, dildo, jewel, gemstone, flame, glowing object, "
       "extra hands, extra arms, multiple hands, deformed hand, malformed hand, "
       "deformed arm, malformed arm, arm behind back, hidden hand, missing arm, "
       "hand fused with body, melted hand, "
       "transparent hand, translucent hand, ghost hand, transparent arm, translucent arm, "
       "faded arm, double arm, two forearms, overlapping arms, see-through skin, "
       "arm passing through body, hand emerging from stomach, hand growing out of belly")

JOBS = {
    # name -> (source frame in r9_frames, pussy, act, seed, denoise)
    # b-variants: source is a HAND-PRESENT anchor in r9_work instead of
    # the melted frame (the melted frames carry no hand shape to keep).
    "mid_S2b": ("../r9_work/kf9_E1.png",
                "detailed pussy, spread pussy, open pussy, wet pussy, glistening pussy",
                ", (visible left forearm:1.15), solid opaque forearm, clearly outlined forearm, "
                "forearm descending diagonally across lower belly, left palm sliding down over "
                "the front of inner thigh, hand halfway between pussy and thigh, fingers "
                "pointing down along thigh, hand clearly in front of body, elbow bent pointing "
                "outward, upper body leaning slightly forward" + REST_B,
                20261361, 0.55),
    "mid_S13b": ("../r9_work/kf9_E3C.png",
                 "detailed pussy, spread pussy, open pussy, wet pussy, glistening pussy",
                 ", (visible left forearm:1.15), solid opaque forearm, clearly outlined forearm, "
                 "forearm descending diagonally across lower belly, left hand sliding along the "
                 "front of inner thigh toward pussy, palm down over inner thigh, fingers "
                 "extended pointing toward pussy, hand clearly in front of body, elbow bent "
                 "pointing outward, upper body leaning slightly forward" + REST_B,
                 20261361, 0.55),
    "mid_S2": ("S2_f3.png",
               "detailed pussy, spread pussy, open pussy, wet pussy, glistening pussy",
               ", (visible left forearm:1.15), solid opaque forearm, clearly outlined forearm, "
               "forearm descending diagonally across lower belly, left palm sliding down over "
               "the front of inner thigh, hand halfway between pussy and thigh, fingers "
               "pointing down along thigh, hand clearly in front of body, elbow bent pointing "
               "outward, upper body leaning slightly forward" + REST_B,
               20261351, 0.50),
    "mid_S13": ("S13_f3.png",
                "detailed pussy, spread pussy, open pussy, wet pussy, glistening pussy",
                ", (visible left forearm:1.15), solid opaque forearm, clearly outlined forearm, "
                "forearm descending diagonally across lower belly, left hand sliding along the "
                "front of inner thigh toward pussy, palm down over inner thigh, fingers "
                "extended pointing toward pussy, hand clearly in front of body, elbow bent "
                "pointing outward, upper body leaning slightly forward" + REST_B,
                20261351, 0.55),
}


def build_pos(pussy, act):
    return HEAD.format(pussy=pussy) + HAIR + ", " + MID + EXPR + BODY + TAIL.format(scene=SCENE_CORE + act)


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


def run_one(name):
    frame_name, pussy, act, seed, denoise = JOBS[name]
    src = os.path.join(ROOT, "r9_frames", frame_name)
    assert os.path.exists(src), f"MISSING frame {src}"
    im = Image.open(src).convert("RGB")
    assert im.size in ((704, 1024), (832, 1216)), (frame_name, im.size)
    staged = f"r9_fixsrc_{name}.png"
    im.resize((832, 1216), Image.LANCZOS).save(os.path.join(ROOT, "input", staged))
    prefix = f"r9_fix_{name}"
    wf = workflow(build_pos(pussy, act), seed, denoise, staged, prefix)
    body = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode()
    req = urllib.request.Request(API + "/prompt", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        pid = json.load(r)["prompt_id"]
    print(f"[{name}] queued {pid} src={frame_name} seed={seed} denoise={denoise}", flush=True)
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
                for im2 in node.get("images", []):
                    files.append(im2)
            if not files:
                print(f"[{name}] NO OUTPUT", flush=True)
                return False
            imf = files[0]
            url = (API + "/view?filename=" + urllib.parse.quote(imf["filename"])
                   + "&subfolder=" + urllib.parse.quote(imf.get("subfolder", ""))
                   + "&type=" + imf.get("type", "output"))
            out832 = os.path.join(WORK, f"kf9_{name}.png")
            urllib.request.urlretrieve(url, out832)
            got = Image.open(out832).convert("RGB")
            got.resize((704, 1024), Image.LANCZOS).save(os.path.join(WORK, f"kf9_{name}_704.png"))
            print(f"[{name}] done in {time.time()-t0:.0f}s -> {out832}", flush=True)
            return True
        if time.time() - t0 > 1500:
            print(f"[{name}] TIMEOUT", flush=True)
            return False


if __name__ == "__main__":
    names = sys.argv[1:] or ["mid_S2", "mid_S13"]
    for n in names:
        run_one(n)
    print("KF9_FIX_DONE")
