#!/usr/bin/env python3
"""Round 10 keyframes: unify the acting arm to ONE configuration.

Pixel audit of the r7/r8 anchors (see EXPERIMENT log, round 10):
  RIGHT-arm group (her right forearm crosses the belly surface from
  screen-left, elbow at her right waist): kf7_mid_b, kf7_deep_b,
  kf7_kupaa_c, kf8_mid_s2, kf8_mid_s5  -- the majority (5/8).
  LEFT-arm group (forearm descends diagonally from screen-right):
  kf7_guri_a, kf7_deep_a.  From-above (forearm hidden in belly fold):
  kf7_guri_b.
The r7/r8 "hand exchange" the user saw was this mixture morphing into
itself; r9's mirror-flip cure was rejected ("space-time is warped").
Round 10 therefore remakes ONLY the minority-role anchors (guri / out /
slot-14 variant) in the majority geometry: i2i FROM majority anchors
(mid_b / mid_s5 / deep_b) so the belly-crossing right forearm is
inherited, with right-hand prompt wording. NO flipped assets anywhere.

Usage: kf_batch_r10.py [name ...]  (default: all 5 candidates)
Runs ON Studio against the isolated instance :8189.
"""
import json, os, sys, time, urllib.parse, urllib.request, uuid

API = "http://127.0.0.1:8189"
CKPT = "prefectiousXLNSFW_v10.safetensors"
ROOT = os.path.expanduser("~/ComfyUI")
WORK = os.path.join(ROOT, "r10_work")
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
REST_L = ", left arm hanging down beside body, left hand resting on bed beside hip"
ARM_R = (", (right hand on pussy:1.2), (visible right forearm:1.15), solid opaque forearm, "
         "forearm lying flat across lower belly, elbow bent at right side of waist, "
         "wrist resting on inner thigh")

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
       "vertical forearm, forearm descending from above, hidden forearm, wrist only, "
       "left hand on pussy, both hands on pussy")

PHASES = {
    "guri":  ("detailed pussy, spread pussy, open pussy, visible clitoris, swollen clitoris",
              "aroused expression, lips parted, mouth slightly open, heavy blush, looking at viewer, ",
              ARM_R + ", (fingering:1.15), fingertips rubbing clitoris, fingers spread pressing around clitoris, masturbation, upper body leaning slightly forward" + REST_L),
    "out":   ("detailed pussy, spread pussy, open pussy, wet pussy, glistening pussy",
              "panting expression, mouth slightly open, flushed face, relaxed aroused expression, looking at viewer, ",
              ARM_R + ", wet fingertips resting on labia, fingers just pulled out of pussy, glistening wet fingers, upper body leaning back slightly, shoulders relaxed" + REST_L),
    "gurid": ("detailed pussy, open pussy, visible clitoris, swollen clitoris",
              "moaning expression, mouth open, eyes half closed, eyebrows raised, pleasure expression, heavy blush, ",
              ARM_R + ", (fingering:1.2), two fingertips pressing firmly around clitoris, fingers pressing deep, knuckles visible, shoulders hunched, upper body leaning forward" + REST_L),
}

# name -> (base input file, phase, seed, denoise)
JOBS = {
    "guriR_a1": ("r10_base_mids5.png", "guri", 20261301, 0.60),
    "guriR_a2": ("r10_base_midb.png", "guri", 20261311, 0.60),
    "outR_1":   ("r10_base_mids5.png", "out", 20261321, 0.55),
    "outR_2":   ("r10_base_midb.png", "out", 20261331, 0.55),
    "guriR_b1": ("r10_base_deepb.png", "gurid", 20261341, 0.60),
}

BASES = {
    "r10_base_mids5.png": os.path.join(ROOT, "r8_work", "kf8_mid_s5.png"),
    "r10_base_midb.png": os.path.join(ROOT, "r7_work", "kf7_mid_b.png"),
    "r10_base_deepb.png": os.path.join(ROOT, "r7_work", "kf7_deep_b.png"),
}


def stage_bases():
    from PIL import Image
    for dst, src in BASES.items():
        assert os.path.exists(src), f"MISSING base {src}"
        im = Image.open(src).convert("RGB")
        assert im.size == (832, 1216), (src, im.size)
        im.save(os.path.join(ROOT, "input", dst))
        print(f"[stage] {src} -> input/{dst}", flush=True)


def build_pos(phase):
    pussy, expr, act = PHASES[phase]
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


def run_one(name):
    base, phase, seed, denoise = JOBS[name]
    prefix = f"r10_raw_{name}"
    wf = workflow(build_pos(phase), seed, denoise, base, prefix)
    body = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode()
    req = urllib.request.Request(API + "/prompt", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        pid = json.load(r)["prompt_id"]
    print(f"[{name}] queued {pid} base={base} phase={phase} seed={seed} denoise={denoise}", flush=True)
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
            out_path = os.path.join(WORK, f"kf10_{name}.png")
            urllib.request.urlretrieve(url, out_path)
            print(f"[{name}] done in {time.time()-t0:.0f}s -> {out_path}", flush=True)
            return
        if time.time() - t0 > 1500:
            print(f"[{name}] TIMEOUT", flush=True)
            return


if __name__ == "__main__":
    stage_bases()
    names = sys.argv[1:] or list(JOBS.keys())
    for n in names:
        run_one(n)
    print("KF10_DONE")
