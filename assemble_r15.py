#!/usr/bin/env python3
"""Round 15 assembly v2: waypoint interpolation through existing anchors.

The generated midpoints (mid_batch_r15) FAILED visual inspection: the
inpaint redrew the whole arm chain from the melted morph base and
hallucinated a sleeve / a tan thick arm / a shoulder object / giant or
extra hands (7/7 unusable). They are NOT used here.

Instead, segments whose hand travel is large are routed through an
EXISTING solid anchor whose hand state lies on the natural path:
  guri>out, out>deep, deep>out  -> via mid  (fingertip half inserted)
  deep>kupaa, deep>guri         -> via out  (fingers withdrawn, resting)
Each routed segment is interpolated [A,X] x3 + [X,B] x3, halving the
per-step hand travel; the centre slot is the waypoint anchor itself.
Remaining segments keep the plain x6 pass. All files verified BEFORE
queueing. Usage: assemble_r15.py
Runs ON Studio against the isolated instance :8189.
Output: ~/ComfyUI/r13_work/r15_spliced/f0001..f0091.png (704x1024).
"""
import glob, json, os, sys, time, urllib.request, uuid
from PIL import Image

API = "http://127.0.0.1:8189"
WORK = os.path.expanduser("~/ComfyUI/r13_work")
INP = os.path.expanduser("~/ComfyUI/input")
OUT = os.path.expanduser("~/ComfyUI/output")
W, H = 704, 1024

TIMELINE = ["guri", "out", "deep", "out", "mid", "out", "deep", "kupaa",
            "kupaa", "out", "deep", "out", "mid", "out", "deep", "guri"]
KF_FILE = {"guri": "kf_r14guri.png", "out": "kf_r14outR.png", "deep": "kf_r14deepR.png",
           "kupaa": "kf_r14kupaa.png", "mid": "kf_r14mid.png"}
SEG_OF_PAIR = {("guri", "out"): "guri_out", ("out", "deep"): "out_deep",
               ("deep", "out"): "deep_out", ("out", "mid"): "out_mid",
               ("mid", "out"): "mid_out", ("deep", "kupaa"): "deep_kupaa",
               ("kupaa", "out"): "kupaa_out", ("deep", "guri"): "deep_guri"}
WAYPOINT = {"guri_out": "mid", "out_deep": "mid", "deep_out": "mid",
            "deep_kupaa": "out", "deep_guri": "out"}

def load832(path):
    im = Image.open(path).convert("RGB")
    if im.size != (832, 1216):
        print(f"BAD SIZE {path} {im.size}"); sys.exit(3)
    return im

# ---- verify everything first (round-6 lesson) ----
for ph, fn in KF_FILE.items():
    p = os.path.join(WORK, fn)
    if not os.path.exists(p):
        print(f"MISSING ANCHOR {p}"); sys.exit(3)
    load832(p)
routed = {}
for i in range(15):
    seg = SEG_OF_PAIR.get((TIMELINE[i], TIMELINE[i + 1]))
    if seg and seg in WAYPOINT and seg not in routed:
        routed[seg] = WAYPOINT[seg]
print("anchors verified; routed segments:", routed, flush=True)

def to_input(im832, name):
    im832.resize((W, H), Image.LANCZOS).save(os.path.join(INP, name))
    return name

anchor_names = []
for i, ph in enumerate(TIMELINE):
    anchor_names.append(to_input(load832(os.path.join(WORK, KF_FILE[ph])), f"r15_anchor_{i:02d}.png"))
seg_inputs = {}
for seg, x_ph in routed.items():
    for i in range(15):
        if SEG_OF_PAIR.get((TIMELINE[i], TIMELINE[i + 1])) == seg:
            a_ph, b_ph = TIMELINE[i], TIMELINE[i + 1]
            break
    seg_inputs[seg] = (
        to_input(load832(os.path.join(WORK, KF_FILE[a_ph])), f"r15_hA_{seg}.png"),
        to_input(load832(os.path.join(WORK, KF_FILE[x_ph])), f"r15_hX_{seg}.png"),
        to_input(load832(os.path.join(WORK, KF_FILE[b_ph])), f"r15_hB_{seg}.png"))

def rife_workflow(img_names, mult, prefix):
    wf = {"1": {"class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "prefectiousXLNSFW_v10.safetensors"}}}
    prev = None
    for i, nm in enumerate(img_names):
        nid = str(20 + i)
        wf[nid] = {"class_type": "LoadImage", "inputs": {"image": nm}}
        if prev is None:
            prev = nid
        else:
            bid = str(60 + i)
            wf[bid] = {"class_type": "ImageBatch", "inputs": {"image1": [prev, 0], "image2": [nid, 0]}}
            prev = bid
    wf["90"] = {"class_type": "RIFE VFI", "inputs": {
        "frames": [prev, 0], "ckpt_name": "rife49.pth", "multiplier": mult,
        "clear_cache_after_n_frames": 10, "fast_mode": True, "ensemble": True,
        "scale_factor": 1.0, "dtype": "float32", "torch_compile": False, "batch_size": 1}}
    wf["91"] = {"class_type": "SaveImage", "inputs": {"images": ["90", 0], "filename_prefix": prefix}}
    return wf

def run_rife(img_names, mult, prefix, expect):
    for old in glob.glob(os.path.join(OUT, prefix + "_*.png")):
        os.remove(old)
    wf = rife_workflow(img_names, mult, prefix)
    body = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode()
    req = urllib.request.Request(API + "/prompt", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        pid = json.load(r)["prompt_id"]
    print(f"queued {prefix} ({len(img_names)} imgs x{mult}) {pid}", flush=True)
    t0 = time.time()
    while True:
        time.sleep(8)
        with urllib.request.urlopen(API + "/history/" + pid) as r:
            hist = json.load(r)
        if pid in hist:
            st = hist[pid].get("status", {})
            if st.get("status_str") == "error":
                print("ERROR", prefix, st); sys.exit(1)
            break
        if time.time() - t0 > 1800:
            print("TIMEOUT", prefix); sys.exit(1)
    files = sorted(glob.glob(os.path.join(OUT, prefix + "_*.png")))
    if len(files) != expect:
        print(f"{prefix}: EXPECTED {expect} FRAMES, GOT {len(files)}"); sys.exit(1)
    print(f"{prefix}: {len(files)} frames in {time.time()-t0:.0f}s", flush=True)
    return [Image.open(f).convert("RGB") for f in files]

# ---- base pass x6 ----
frames = run_rife(anchor_names, 6, "r15full", 91)

# ---- splice routed segments via waypoint anchors ----
for seg, (an, xn, bn) in seg_inputs.items():
    halfA = run_rife([an, xn], 3, f"r15hA_{seg}", 4)   # A, x1, x2, X
    halfB = run_rife([xn, bn], 3, f"r15hB_{seg}", 4)   # X, y1, y2, B
    x_img = Image.open(os.path.join(INP, xn)).convert("RGB")
    for i in range(15):
        if SEG_OF_PAIR.get((TIMELINE[i], TIMELINE[i + 1])) == seg:
            b = 6 * i
            frames[b + 1] = halfA[1]
            frames[b + 2] = halfA[2]
            frames[b + 3] = x_img
            frames[b + 4] = halfB[1]
            frames[b + 5] = halfB[2]
    print(f"spliced {seg} via {routed[seg]}", flush=True)

out_dir = os.path.join(WORK, "r15_spliced")
os.makedirs(out_dir, exist_ok=True)
for i, fr in enumerate(frames):
    fr.save(os.path.join(out_dir, f"f{i + 1:04d}.png"))
print(f"ASSEMBLE15_DONE {len(frames)} frames -> {out_dir}")
