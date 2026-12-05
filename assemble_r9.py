#!/usr/bin/env python3
"""Round 9 assembly: segment-wise RIFE over the exchange timeline.

Unlike r7's single 16-anchor RIFE batch, each segment is interpolated
on its own (RIFE is pairwise-deterministic, so results are identical),
which lets one segment be re-run with a solidified mid anchor (the r8
repair) without touching the others. Normal segment: [A, B] x6 ->
7 frames. Mid segment: [A, M, B] x3 -> 7 frames. Concatenation drops
each segment's first frame except the first segment's, giving
nseg*6+1 frames total (15 segments -> 91 frames, 6.07s at 15fps).

Anchors (832x1216 masters, downscaled to 704x1024 here):
  A-side (existing): mid_b / deep_b (kf7), E1 / E2C / E3C / E4C / B1C /
  B2C (kf9, r9_work). All inputs are verified to exist BEFORE anything
  is queued (round 6 staging lesson).

Usage: assemble_r9.py [--only S2,S3] [--mid S2=kf9_X] [--frames DIR]
Runs ON Studio against the isolated instance :8189.
"""
import json, os, sys, time, urllib.request, uuid
from PIL import Image

API = "http://127.0.0.1:8189"
ROOT = os.path.expanduser("~/ComfyUI")
INP = os.path.join(ROOT, "input")
W, H = 704, 1024

ANCHORS = {
    "mid_b": os.path.join(ROOT, "r7_work", "kf7_mid_b.png"),
    "deep_b": os.path.join(ROOT, "r7_work", "kf7_deep_b.png"),
    "E1": os.path.join(ROOT, "r9_work", "kf9_E1.png"),
    "E15": os.path.join(ROOT, "r9_work", "kf9_E15.png"),
    "E2C": os.path.join(ROOT, "r9_work", "kf9_E2C.png"),
    "E3C": os.path.join(ROOT, "r9_work", "kf9_E3C.png"),
    "E3D": os.path.join(ROOT, "r9_work", "kf9_E3D.png"),
    "E4C": os.path.join(ROOT, "r9_work", "kf9_E4C.png"),
    "B1C": os.path.join(ROOT, "r9_work", "kf9_B1C.png"),
    "B2C": os.path.join(ROOT, "r9_work", "kf9_B2C.png"),
}

# timeline variants: with the E15 half-retire anchors (plan B) or
# without them (plan A, more act-phase anchors). Chosen by --plan.
PLANS = {
    "A": ["mid_b", "deep_b", "mid_b", "E1", "E2C", "E3C", "E4C", "B1C",
          "B2C", "B1C", "E4C", "E3C", "E2C", "E1", "deep_b"],
    "B": ["mid_b", "deep_b", "E1", "E15", "E2C", "E3C", "E4C", "B1C",
          "B2C", "B1C", "E4C", "E3C", "E2C", "E15", "E1"],
    # plan C: E3C (A's hand parked on the screen-right thigh) doubles as
    # the half-retire anchor; E3D is B's unload (hand on screen-left
    # thigh). Both exchanges run through the same beat images.
    "C": ["mid_b", "deep_b", "E1", "E3C", "E2C", "E3D", "E4C", "B1C",
          "B2C", "B1C", "E4C", "E3D", "E2C", "E3C", "E1"],
}


def stage(name):
    src = ANCHORS[name]
    assert os.path.exists(src), f"MISSING anchor {name}: {src}"
    im = Image.open(src).convert("RGB")
    assert im.size == (832, 1216), (name, im.size)
    dst = f"r9_anchor_{name}.png"
    im.resize((W, H), Image.LANCZOS).save(os.path.join(INP, dst))
    return dst


def stage_mid(path):
    im = Image.open(path).convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.LANCZOS)
    dst = "r9_mid_" + os.path.basename(path)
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
    plan = "A"
    only = None
    mids = {}
    frames_dir = os.path.join(ROOT, "r9_frames")
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--plan":
            plan = args[i + 1]; i += 2
        elif a == "--only":
            only = set(args[i + 1].split(",")); i += 2
        elif a == "--mid":
            k, v = args[i + 1].split("=", 1)
            mids[k] = os.path.expanduser(v); i += 2
        elif a == "--frames":
            frames_dir = os.path.expanduser(args[i + 1]); i += 2
        else:
            i += 1
    slots = PLANS[plan]
    segs = []
    for k in range(len(slots)):
        a = slots[k]
        b = slots[(k + 1) % len(slots)]
        segs.append((f"S{k}", a, b))
    os.makedirs(frames_dir, exist_ok=True)

    # verify + stage everything needed first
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
    print(f"plan {plan}: {len(segs)} segments; staged {len(staged)} anchors", flush=True)

    full = []
    for tag, a, b in segs:
        if only and tag not in only:
            continue
        if tag in staged_mid:
            files = [staged[a], staged_mid[tag], staged[b]]
            outs = rife(files, 3, f"r9_seg_{tag}")
        else:
            files = [staged[a], staged[b]]
            outs = rife(files, 6, f"r9_seg_{tag}")
        assert len(outs) == 7, (tag, len(outs))
        print(f"[{tag}] {a}->{b}: 7 frames", flush=True)
        for j, p in enumerate(outs):
            dst = os.path.join(frames_dir, f"{tag}_f{j}.png")
            Image.open(p).convert("RGB").save(dst)
            if j > 0 or not full:
                full.append(dst)
    if not only:
        for idx, p in enumerate(full):
            Image.open(p).convert("RGB").save(
                os.path.join(frames_dir, f"full_f{idx + 1:03d}.png"))
        print(f"FULL {len(full)} frames -> {frames_dir}", flush=True)
    print("ASSEMBLE_R9_DONE")


if __name__ == "__main__":
    main()
