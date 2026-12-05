#!/usr/bin/env python3
"""Round 9 keyframes: the hand-exchange EPISODE (5 beats), full-frame i2i.

User's round-8 finding: at the left/right hand exchange the forearm
penetrates the belly, because r7/r8 morph directly between two contact
poses whose arm configurations differ (surface forearm across the belly
in mid_b/deep_b vs wrist hidden in the belly fold in guri_b). His
prescription: an exchange needs PROCESS, not a morph shortcut:
  1. withdraw the fingers (contact ends, hand lifts off)
  2. retire the used hand behind / beside the body
  3. unload the other arm (hand leaves the bed, weight shifts)
  4. bring the new hand forward ALONG THE FRONT of the body
  5. insert with the new hand
Round 9 therefore drops the belly-fold configuration from the timeline
entirely: hand A = surface forearm from screen-right (mid_b/deep_b),
hand B = mirror surface forearm from screen-left (new B1/B2), and the
two are only ever connected through the beat keyframes below. The loop
seam reuses the same beat images in reverse (no shortcut there either).

Chain (each beat is i2i from the previous adopted frame for continuity):
  E1 withdraw : src kf7_deep_b  (A fingers leave, hand hovers in front)
  E2 retire   : src r5_base/P1  (both hands on the bed beside the hips)
  E3 unload   : src E2          (B forearm lifts off the bed)
  E4 forward  : src E3          (B hand travels in front of the thigh)
  B1 guri-B   : src E4          (B contacts, forearm from screen-left)
  B2 deep-B   : src B1          (B deep)
Naming: A = "left hand" (screen-right origin, as in kf7), B = "right
hand" (screen-left origin). Usage:
  kf_batch_r9.py NAME [--seed N] [--denoise X] [--src PATH] [--out TAG]
Runs ON Studio against the isolated instance :8189.
"""
import json, os, shutil, sys, time, urllib.parse, urllib.request, uuid
from PIL import Image

API = "http://127.0.0.1:8189"
CKPT = "prefectiousXLNSFW_v10.safetensors"
ROOT = os.path.expanduser("~/ComfyUI")
WORK = os.path.join(ROOT, "r9_work")
os.makedirs(WORK, exist_ok=True)
INP = os.path.join(ROOT, "input")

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
REST_A = ", left arm hanging down beside body, left hand resting on bed beside left hip"
ARM_A = (", (visible left forearm:1.15), solid opaque forearm, clearly outlined forearm, "
         "forearm descending diagonally across lower belly, elbow bent pointing outward")
ARM_B = (", (visible right forearm:1.15), solid opaque forearm, clearly outlined forearm, "
         "forearm lying along inner thigh, elbow bent pointing outward, wrist resting on inner thigh")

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
       "arm passing through body, hand emerging from stomach, hand growing out of belly, "
       "wrist hidden behind belly, hand inside body")

PUSSY_OPEN = "detailed pussy, spread pussy, open pussy, wet pussy, glistening pussy"

# name -> (default source, pussy, expression, act, seed, denoise, extra_neg)
JOBS = {
    "E1": (os.path.join(ROOT, "r7_work", "kf7_deep_b.png"),
           PUSSY_OPEN,
           "aroused expression, lips parted, mouth slightly open, heavy blush, looking at viewer, ",
           ARM_A + ", fingers just pulled out of pussy, wet fingertips hovering just in front of pussy, "
                   "hand lifted off pussy, fingers slightly curled, glistening wet fingers, "
                   "upper body leaning slightly forward" + REST_B,
           20261301, 0.60, ""),
    "E1B": (os.path.join(ROOT, "r7_work", "kf7_deep_b.png"),
            PUSSY_OPEN,
            "aroused expression, lips parted, mouth slightly open, heavy blush, looking at viewer, ",
            ARM_A + ", (hand raised above pussy:1.25), palm facing down, fingers dangling loosely, "
                    "hand not touching pussy, small gap between wet fingertips and pussy, "
                    "fingers just pulled out, glistening wet fingers, "
                    "upper body leaning slightly forward" + REST_B,
            20261311, 0.65, "fingering, fingers inside pussy, pressing clitoris, rubbing clitoris, touching pussy"),
    "E2": (os.path.join(INP, "r5_base.png"),
           "detailed pussy, spread pussy, open pussy",
           "relaxed aroused expression, lips parted, catching her breath, heavy blush, looking at viewer, ",
           ", both arms hanging down beside body, both hands resting on bed beside hips, "
           "palms down on white bed sheets, hands visible on the bed beside hips, "
           "no hand between legs, sitting upright, shoulders relaxed",
           20261301, 0.60, "fingering, hand on pussy, masturbation, touching pussy"),
    "E2B": (os.path.join(INP, "r5_base.png"),
            "detailed pussy, spread pussy, open pussy",
            "relaxed aroused expression, lips parted, catching her breath, heavy blush, looking at viewer, ",
            ", (both hands flat on the bed:1.2), palms down, fingers spread on white bed sheets, "
            "hands resting on the bed in front of hips beside thighs, arms reaching down beside body, "
            "elbows slightly bent, hands visible, no hand between legs, sitting upright, shoulders relaxed",
            20261311, 0.65, "fingering, hand on pussy, masturbation, touching pussy, hidden hand, hands behind body"),
    "E2C": (os.path.join(WORK, "kf9_E1.png"),
            "detailed pussy, spread pussy, open pussy",
            "relaxed aroused expression, lips parted, catching her breath, heavy blush, looking at viewer, ",
            ", (both hands resting on thighs:1.2), palms down on front of thighs, hands parked on top "
            "of thighs near hips, fingers relaxed and slightly spread on thighs, arms relaxed hanging "
            "at sides, elbows slightly bent, no hand touching pussy, sitting upright, shoulders relaxed",
            20261321, 0.62, "fingering, hand on pussy, masturbation, touching pussy, fingers inside pussy"),
    "E15": (os.path.join(WORK, "kf9_E1.png"),
            PUSSY_OPEN,
            "aroused expression, lips parted, mouth slightly open, heavy blush, looking at viewer, ",
            ", (left hand on thigh:1.2), left palm flat on the front of thigh, fingers pointing down "
            "along thigh, hand slid down away from pussy, (visible left forearm:1.15), solid opaque "
            "forearm, forearm lying diagonally across lower belly onto thigh, elbow bent pointing "
            "outward" + REST_B,
            20261331, 0.58, ""),
    "E3C": (os.path.join(WORK, "kf9_E2C.png"),
            "detailed pussy, spread pussy, open pussy",
            "aroused expression, lips parted, mouth slightly open, heavy blush, looking at viewer, ",
            ", (right hand on thigh:1.2), right palm down on top of thigh near hip, fingers relaxed "
            "on thigh, (visible right forearm:1.15), solid opaque forearm, forearm resting along the "
            "front of thigh, elbow bent pointing outward, upper body weight shifted sideways, "
            "one shoulder raised, left arm hanging down beside body",
            20261331, 0.62, "fingering, hand on pussy, masturbation, touching pussy"),
    "B2R": (os.path.join(ROOT, "r7_work", "kf7_deep_b.png"),
            "detailed pussy, open pussy, fingers inserted in pussy",
            "moaning expression, mouth open, eyes half closed, eyebrows raised, pleasure expression, heavy blush, ",
            ", (visible forearm on the left side of the image:1.25), solid opaque forearm, forearm "
            "descending diagonally across lower belly from the left side of the image, elbow bent "
            "pointing outward, (right hand on pussy:1.2) on the left side of the image, "
            "(fingering:1.2), two fingers inserted deep into pussy, fingers inside pussy, "
            "knuckles visible, shoulders hunched, upper body leaning forward, "
            "left arm hanging down beside body",
            20261341, 0.70, ""),
    "B1R": (os.path.join(WORK, "kf9_B2R.png"),
            "detailed pussy, spread pussy, open pussy, visible clitoris, swollen clitoris",
            "aroused expression, lips parted, mouth slightly open, heavy blush, looking at viewer, ",
            ", (visible forearm on the left side of the image:1.2), solid opaque forearm, forearm "
            "lying along inner thigh on the left side of the image, elbow bent pointing outward, "
            "wrist resting on inner thigh, (right hand on pussy:1.2), (fingering:1.15), "
            "fingertips rubbing clitoris, fingers spread pressing around clitoris, masturbation, "
            "upper body leaning slightly forward, left arm hanging down beside body",
            20261341, 0.60, ""),
    "E4R": (os.path.join(WORK, "kf9_B1R.png"),
            PUSSY_OPEN,
            "aroused expression, lips parted, mouth slightly open, heavy blush, looking at viewer, ",
            ", (visible forearm on the left side of the image:1.2), solid opaque forearm, forearm "
            "lying along the front of inner thigh on the left side of the image, elbow bent "
            "pointing outward, fingers just pulled out of pussy, wet fingertips hovering over "
            "inner thigh in front of pussy, hand lifted off pussy, glistening wet fingers, "
            "left arm hanging down beside body",
            20261341, 0.60, ""),
    "E3R": (os.path.join(WORK, "kf9_E4R.png"),
            "detailed pussy, spread pussy, open pussy",
            "aroused expression, lips parted, mouth slightly open, heavy blush, looking at viewer, ",
            ", (hand resting on the thigh on the left side of the image:1.25), palm down on top "
            "of the thigh on the left side of the image near the hip, fingers relaxed on thigh, "
            "(visible forearm on the left side of the image:1.15), solid opaque forearm, forearm "
            "resting along the front of the thigh, elbow bent pointing outward, "
            "upper body weight shifted sideways, left arm hanging down beside body",
            20261341, 0.58, "fingering, hand on pussy, masturbation, touching pussy"),
    "E3D": (os.path.join(WORK, "kf9_E2C.png"),
            "detailed pussy, spread pussy, open pussy",
            "aroused expression, lips parted, mouth slightly open, heavy blush, looking at viewer, ",
            ", (hand resting on the thigh on the left side of the image:1.3), palm down on top of "
            "the thigh on the left side of the image near the hip, fingers relaxed on thigh, "
            "(visible forearm on the left side of the image:1.15), solid opaque forearm, forearm "
            "resting along the front of the thigh on the left side of the image, elbow bent "
            "pointing outward, upper body weight shifted sideways, one shoulder raised, "
            "the other arm hanging down beside body on the right side of the image",
            20261341, 0.62, "fingering, hand on pussy, masturbation, touching pussy"),
    "E4C": (os.path.join(WORK, "kf9_E3D.png"),
            PUSSY_OPEN,
            "aroused expression, lips parted, mouth slightly open, heavy blush, looking at viewer, ",
            ", (hand in front of the thigh on the left side of the image:1.2), palm facing down, "
            "hand hovering over the front of inner thigh on the left side of the image, fingers "
            "extended pointing toward pussy, (visible forearm:1.15), solid opaque forearm, "
            "forearm lying along the front of inner thigh, hand clearly in front of body, "
            "elbow bent pointing outward, the other arm hanging down beside body",
            20261341, 0.58, ""),
    "B1C": (os.path.join(WORK, "kf9_E4C.png"),
            "detailed pussy, spread pussy, open pussy, visible clitoris, swollen clitoris",
            "aroused expression, lips parted, mouth slightly open, heavy blush, looking at viewer, ",
            ARM_B + ", (right hand on pussy:1.2) on the left side of the image, (fingering:1.15), fingertips rubbing clitoris, "
                    "fingers spread pressing around clitoris, masturbation, "
                    "upper body leaning slightly forward, left arm hanging down beside body",
            20261341, 0.60, ""),
    "B2C": (os.path.join(WORK, "kf9_B1C.png"),
            "detailed pussy, open pussy, fingers inserted in pussy",
            "moaning expression, mouth open, eyes half closed, eyebrows raised, pleasure expression, heavy blush, ",
            ARM_B + ", (right hand on pussy:1.2) on the left side of the image, (fingering:1.2), two fingers inserted deep into pussy, "
                    "fingers inside pussy, knuckles visible, shoulders hunched, "
                    "upper body leaning forward, left arm hanging down beside body",
            20261341, 0.60, ""),
    "E3B": (os.path.join(WORK, "kf9_E2C.png"),
            "detailed pussy, spread pussy, open pussy",
            "aroused expression, lips parted, mouth slightly open, heavy blush, looking at viewer, ",
            ", (right forearm raised:1.15), right hand lifted off the thigh, right hand hovering "
            "above thigh, right elbow bent pointing outward, upper body weight shifted sideways, "
            "left hand resting on left thigh, palm down on thigh",
            20261321, 0.58, "fingering, hand on pussy, masturbation, touching pussy"),
    "E3": (os.path.join(WORK, "kf9_E2.png"),
           "detailed pussy, spread pussy, open pussy",
           "aroused expression, lips parted, mouth slightly open, heavy blush, looking at viewer, ",
           ", (right forearm raised:1.15), right hand lifted off the bed, right hand hovering "
           "beside thigh, right elbow bent pointing outward, upper body weight shifted sideways, "
           "left arm hanging down beside body, left hand resting on bed beside left hip",
           20261301, 0.58, "fingering, hand on pussy, masturbation, touching pussy"),
    "E4": (os.path.join(WORK, "kf9_E3.png"),
           PUSSY_OPEN,
           "aroused expression, lips parted, mouth slightly open, heavy blush, looking at viewer, ",
           ", (right hand in front of thigh:1.2), right palm facing down, right hand hovering over "
           "the front of inner thigh, fingers extended pointing toward pussy, "
           "(visible right forearm:1.15), solid opaque forearm, forearm lying along the front of "
           "inner thigh, hand clearly in front of body, elbow bent pointing outward" + REST_A,
           20261301, 0.58, ""),
    "E4B": (os.path.join(WORK, "kf9_E3B.png"),
            PUSSY_OPEN,
            "aroused expression, lips parted, mouth slightly open, heavy blush, looking at viewer, ",
            ", (right hand in front of thigh:1.2), right palm facing down, right hand hovering over "
            "the front of inner thigh, fingers extended pointing toward pussy, "
            "(visible right forearm:1.15), solid opaque forearm, forearm lying along the front of "
            "inner thigh, hand clearly in front of body, elbow bent pointing outward, "
            "left hand resting on left thigh, palm down on thigh",
            20261321, 0.58, ""),
    "B1B": (os.path.join(WORK, "kf9_E4B.png"),
            "detailed pussy, spread pussy, open pussy, visible clitoris, swollen clitoris",
            "aroused expression, lips parted, mouth slightly open, heavy blush, looking at viewer, ",
            ARM_B + ", (right hand on pussy:1.2), (fingering:1.15), fingertips rubbing clitoris, "
                    "fingers spread pressing around clitoris, masturbation, "
                    "upper body leaning slightly forward, left hand resting on left thigh, palm down on thigh",
            20261321, 0.60, ""),
    "B2B": (os.path.join(WORK, "kf9_B1B.png"),
            "detailed pussy, open pussy, fingers inserted in pussy",
            "moaning expression, mouth open, eyes half closed, eyebrows raised, pleasure expression, heavy blush, ",
            ARM_B + ", (right hand on pussy:1.2), (fingering:1.2), two fingers inserted deep into pussy, "
                    "fingers inside pussy, knuckles visible, shoulders hunched, "
                    "upper body leaning forward, left hand resting on left thigh, palm down on thigh",
            20261321, 0.60, ""),
    "B1": (os.path.join(WORK, "kf9_E4.png"),
           "detailed pussy, spread pussy, open pussy, visible clitoris, swollen clitoris",
           "aroused expression, lips parted, mouth slightly open, heavy blush, looking at viewer, ",
           ARM_B + ", (right hand on pussy:1.2), (fingering:1.15), fingertips rubbing clitoris, "
                   "fingers spread pressing around clitoris, masturbation, "
                   "upper body leaning slightly forward" + REST_A,
           20261301, 0.60, ""),
    "B2": (os.path.join(WORK, "kf9_B1.png"),
           "detailed pussy, open pussy, fingers inserted in pussy",
           "moaning expression, mouth open, eyes half closed, eyebrows raised, pleasure expression, heavy blush, ",
           ARM_B + ", (right hand on pussy:1.2), (fingering:1.2), two fingers inserted deep into pussy, "
                   "fingers inside pussy, knuckles visible, shoulders hunched, "
                   "upper body leaning forward" + REST_A,
           20261301, 0.60, ""),
}


def build_pos(pussy, expr, act):
    return HEAD.format(pussy=pussy) + HAIR + ", " + MID + expr + BODY + TAIL.format(scene=SCENE_CORE + act)


def workflow(pos, neg, seed, denoise, src_img, prefix):
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": pos, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["1", 1]}},
        "4": {"class_type": "LoadImage", "inputs": {"image": src_img}},
        "5": {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["1", 2]}},
        "6": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0],
              "negative": ["3", 0], "latent_image": ["5", 0], "seed": seed, "steps": 30,
              "cfg": 6.0, "sampler_name": "dpmpp_2m_sde", "scheduler": "karras",
              "denoise": denoise}},
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": prefix}},
    }


def run_one(name, seed=None, denoise=None, src=None, out_tag=None):
    dsrc, pussy, expr, act, dseed, dden, extra_neg = JOBS[name]
    src_path = src or dsrc
    assert os.path.exists(src_path), f"SOURCE MISSING: {src_path}"
    tag = out_tag or name
    staged = f"r9_src_{tag}.png"
    im = Image.open(src_path).convert("RGB")
    assert im.size == (832, 1216), (src_path, im.size)
    im.save(os.path.join(INP, staged))
    seed = dseed if seed is None else seed
    denoise = dden if denoise is None else denoise
    neg = NEG + (", " + extra_neg if extra_neg else "")
    prefix = f"r9_raw_{tag}"
    wf = workflow(build_pos(pussy, expr, act), neg, seed, denoise, staged, prefix)
    body = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode()
    req = urllib.request.Request(API + "/prompt", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        pid = json.load(r)["prompt_id"]
    print(f"[{tag}] queued {pid} src={os.path.basename(src_path)} seed={seed} denoise={denoise}", flush=True)
    t0 = time.time()
    while True:
        time.sleep(8)
        with urllib.request.urlopen(API + "/history/" + pid) as r:
            hist = json.load(r)
        if pid in hist:
            st = hist[pid].get("status", {})
            if st.get("status_str") == "error":
                print(f"[{tag}] ERROR {st}", flush=True)
                return False
            files = []
            for node in hist[pid].get("outputs", {}).values():
                for im2 in node.get("images", []):
                    files.append(im2)
            if not files:
                print(f"[{tag}] NO OUTPUT", flush=True)
                return False
            imf = files[0]
            url = (API + "/view?filename=" + urllib.parse.quote(imf["filename"])
                   + "&subfolder=" + urllib.parse.quote(imf.get("subfolder", ""))
                   + "&type=" + imf.get("type", "output"))
            out_path = os.path.join(WORK, f"kf9_{tag}.png")
            urllib.request.urlretrieve(url, out_path)
            print(f"[{tag}] done in {time.time()-t0:.0f}s -> {out_path}", flush=True)
            return True
        if time.time() - t0 > 1500:
            print(f"[{tag}] TIMEOUT", flush=True)
            return False


if __name__ == "__main__":
    args = sys.argv[1:]
    name = args[0]
    kw = {}
    i = 1
    while i < len(args):
        a = args[i]
        if a == "--seed":
            kw["seed"] = int(args[i + 1]); i += 2
        elif a == "--denoise":
            kw["denoise"] = float(args[i + 1]); i += 2
        elif a == "--src":
            kw["src"] = os.path.expanduser(args[i + 1]); i += 2
        elif a == "--out":
            kw["out_tag"] = args[i + 1]; i += 2
        else:
            i += 1
    ok = run_one(name, **kw)
    print("KF9_DONE" if ok else "KF9_FAIL")
