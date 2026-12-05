#!/usr/bin/env python3
"""Round 10 assembly: segment-wise RIFE over the unified-arm timeline.

Same engine as assemble_r9.py (per-segment RIFE x6 -> 7 frames, concat
dropping duplicate first frames; 15 slots -> 91 frames), but the
timeline is the r7/r8 shape with ALL anchors in the majority arm
configuration (her right forearm crossing the belly from screen-left):
  slots: guriR_a guriR_a outR mid_b deep_b mid_b outR kupaa_c kupaa_c
         outR mid_b deep_b mid_b outR guriR_b   (+ wrap to guriR_a)
No exchange episode, no flipped anchors.

Kupaa in/out segments (S6, S8) keep r7 trial-2's proven treatment via
--holdcut S6,S8: their 5 middle frames are replaced by [A,A,A,B,B]
(hold + cut) because the midpoint morph ghosts there.

Anchors are the adopted masters staged as r11_work/adopt_<role>.png
(832x1216). All inputs are verified BEFORE anything is queued
(round 6 staging lesson).

Usage: assemble_r10.py [--only S2,S3] [--mid S2=<path>] [--holdcut S6,S8]
       [--frames DIR]
Runs ON Studio against the isolated instance :8189.
"""
import json, os, sys, time, urllib.request, uuid
from PIL import Image

API = "http://127.0.0.1:8189"
ROOT = os.path.expanduser("~/ComfyUI")
INP = os.path.join(ROOT, "input")
W, H = 704, 1024

ANCHORS = {
    "guriR_a": os.path.join(ROOT, "r11_work", "adopt_guriR_a.png"),
    "outR": os.path.join(ROOT, "r11_work", "adopt_outR.png"),
    "guriR_b": os.path.join(ROOT, "r11_work", "adopt_guriR_b.png"),
    "mid_b": os.path.join(ROOT, "r11_work", "adopt_mid_b.png"),
    "deep_b": os.path.join(ROOT, "r11_work", "adopt_deep_b.png"),
    "kupaa_c": os.path.join(ROOT, "r11_work", "adopt_kupaa_c.png"),
}

SLOTS = ["guriR_a", "guriR_a", "outR", "mid_b", "deep_b", "mid_b", "outR",
         "kupaa_c", "kupaa_c", "outR", "mid_b", "deep_b", "mid_b", "outR",
         "guriR_b"]


def stage(name):
    src = ANCHORS[name]
    assert os.path.exists(src), f"MISSING anchor {name}: {src}"
    im = Image.open(src).convert("RGB")
    assert im.size == (832, 1216), (name, im.size)
    dst = f"r11_anchor_{name}.png"
    im.resize((W, H), Image.LANCZOS).save(os.path.join(INP, dst))
    return dst


def stage_mid(path):
    im = Image.open(path).convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.LANCZOS)
    dst = "r11_mid_" + os.path.basename(path)
    im.save(os.path.join(INP, dst))
    return dst


def rife(files, mult, prefix):
    wf = {"1": {"class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "prefectiousXLNSFW_v10.safetensors"}}}
    prev = None
    for i, fn in enumerate(files):
        nid = str(20 + i)
        wf[nid] = {"class_type": "LoadImage", "inputs": {"image": fn}}
        if prev is None:
            prev = nid
        else:
            bid = str(60 + i)
            wf[bid] = {"class_type": "ImageBatch",
                       "inputs": {"image1": [prev, 0], "image2": [nid, 0]}}
            prev = bid
    wf["90"] = {"class_type": "RIFE VFI", "inputs": {
        "frames": [prev, 0], "ckpt_name": "rife49.pth", "multiplier": mult,
        "clear_cache_after_n_frames": 10, "fast_mode": True, "ensemble": True,
        "scale_factor": 1.0, "dtype": "float32", "torch_compile": False, "batch_size": 1}}
    wf["91"] = {"class_type": "SaveImage", "inputs": {"images": ["90", 0],
                                                "filename_prefix": prefix}}
    body = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode()
    req = urllib.request.Request(API + "/prompt", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        pid = json.load(r)["prompt_id"]
    t0 = time.time()
    while True:
        time.sleep(6)
        with urllib.request.urlopen(API + "/history/" + pid) as r:
            hist = json.load(r)
        if pid in hist:
            st = hist[pid].get("status", {})
            if st.get("status_str") == "error":
                print("ERROR", st, flush=True)
                sys.exit(1)
            outs = []
            for node in hist[pid].get("outputs", {}).values():
                for im in node.get("images", []):
                    outs.append(os.path.join(ROOT, "output",
                                             im.get("subfolder", ""), im["filename"]))
            return sorted(outs)
        if time.time() - t0 > 1200:
            print("TIMEOUT", flush=True)
            sys.exit(1)


def main():
    args = sys.argv[1:]
    only = None
    mids = {}
    holdcut = set()
    frames_dir = os.path.join(ROOT, "r11_frames")
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--only":
            only = set(args[i + 1].split(",")); i += 2
        elif a == "--mid":
            k, v = args[i + 1].split("=", 1)
            mids[k] = os.path.expanduser(v); i += 2
        elif a == "--holdcut":
            holdcut = set(args[i + 1].split(",")); i += 2
        elif a == "--frames":
            frames_dir = os.path.expanduser(args[i + 1]); i += 2
        else:
            i += 1
    segs = []
    for k in range(len(SLOTS)):
        segs.append((f"S{k}", SLOTS[k], SLOTS[(k + 1) % len(SLOTS)]))
    os.makedirs(frames_dir, exist_ok=True)

    needed = set()
    for tag, a, b in segs:
        if only and tag not in only:
            continue
        needed.add(a); needed.add(b)
    staged = {n: stage(n) for n in sorted(needed)}
    staged_mid = {}
    for tag, p in mids.items():
        assert os.path.exists(p), f"MISSING mid {p}"
        staged_mid[tag] = stage_mid(p)
    print(f"{len(segs)} segments; staged {len(staged)} anchors; "
          f"holdcut={sorted(holdcut)}", flush=True)

    full = []
    for tag, a, b in segs:
        if only and tag not in only:
            continue
        if tag in staged_mid:
            files = [staged[a], staged_mid[tag], staged[b]]
            outs = rife(files, 3, f"r11_seg_{tag}")
        else:
            files = [staged[a], staged[b]]
            outs = rife(files, 6, f"r11_seg_{tag}")
        assert len(outs) == 7, (tag, len(outs))
        seg_frames = []
        for j, p in enumerate(outs):
            dst = os.path.join(frames_dir, f"{tag}_f{j}.png")
            Image.open(p).convert("RGB").save(dst)
            seg_frames.append(dst)
        if tag in holdcut:
            # r7 trial-2: middle 5 frames -> [A,A,A,B,B] (hold + cut)
            a_img = Image.open(seg_frames[0]).convert("RGB")
            b_img = Image.open(seg_frames[6]).convert("RGB")
            for j, src_img in ((1, a_img), (2, a_img), (3, a_img), (4, b_img), (5, b_img)):
                src_img.save(seg_frames[j])
            print(f"[{tag}] {a}->{b}: 7 frames + HOLDCUT applied", flush=True)
        else:
            print(f"[{tag}] {a}->{b}: 7 frames", flush=True)
        for j, dst in enumerate(seg_frames):
            if j > 0 or not full:
                full.append(dst)
    if not only:
        for idx, p in enumerate(full):
            Image.open(p).convert("RGB").save(
                os.path.join(frames_dir, f"full_f{idx + 1:03d}.png"))
        print(f"FULL {len(full)} frames -> {frames_dir}", flush=True)
    print("ASSEMBLE_R11_DONE")


if __name__ == "__main__":
    main()
