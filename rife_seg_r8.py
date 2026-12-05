#!/usr/bin/env python3
"""Round 8 sub-segment RIFE: re-interpolate ONLY the repaired segments.

For each swing segment type, batch [anchorA, midAnchor, anchorB] and run
RIFE VFI x3 -> (3-1)*3+1 = 7 frames at the segment's original slots:
[A, x1, x2, M, y1, y2, B]. Per-step arm displacement halves vs r7's x6
single-span morph, which is what melted the forearm at the midpoints.

Inputs (704x1024, ComfyUI/input):
  s2: r7_anchor_02.png (guri_b), r8_mid_s2_704.png, r7_anchor_03.png (mid_b)
  s5: r7_anchor_05.png (mid_b),  r8_mid_s5_704.png, r7_anchor_06.png (guri_b)
All inputs are verified to exist BEFORE anything is queued (round 6
staging lesson). Runs ON Studio against the isolated instance :8189.
"""
import json, os, shutil, sys, time, urllib.request, uuid

API = "http://127.0.0.1:8189"
ROOT = os.path.expanduser("~/ComfyUI")
INP = os.path.join(ROOT, "input")

SEGS = {
    "s2": ("r7_anchor_02.png", "kf8_mid_s2_704.png", "r7_anchor_03.png"),
    "s5": ("r7_anchor_05.png", "kf8_mid_s5_704.png", "r7_anchor_06.png"),
}


def main():
    names = sys.argv[1:] or ["s2", "s5"]
    # stage mid anchors into input/ and verify every input exists first
    for tag in names:
        a, m, b = SEGS[tag]
        src = os.path.join(ROOT, "r8_work", m)
        dst = os.path.join(INP, f"r8_{m}")
        assert os.path.exists(src), f"MISSING mid anchor {src}"
        shutil.copy(src, dst)
        for f in (a, f"r8_{m}", b):
            p = os.path.join(INP, f)
            assert os.path.exists(p), f"MISSING input {p}"
            from PIL import Image
            assert Image.open(p).size == (704, 1024), (p, Image.open(p).size)
        print(f"[{tag}] inputs verified: {a}, r8_{m}, {b}", flush=True)

    for tag in names:
        a, m, b = SEGS[tag]
        files = [a, f"r8_{m}", b]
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
            "frames": [prev, 0], "ckpt_name": "rife49.pth", "multiplier": 3,
            "clear_cache_after_n_frames": 10, "fast_mode": True, "ensemble": True,
            "scale_factor": 1.0, "dtype": "float32", "torch_compile": False, "batch_size": 1}}
        wf["91"] = {"class_type": "SaveImage", "inputs": {"images": ["90", 0],
                    "filename_prefix": f"r8_seg_{tag}"}}
        body = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode()
        req = urllib.request.Request(API + "/prompt", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as r:
            pid = json.load(r)["prompt_id"]
        print(f"[{tag}] queued {pid}", flush=True)
        t0 = time.time()
        while True:
            time.sleep(6)
            with urllib.request.urlopen(API + "/history/" + pid) as r:
                hist = json.load(r)
            if pid in hist:
                st = hist[pid].get("status", {})
                if st.get("status_str") == "error":
                    print(f"[{tag}] ERROR {st}", flush=True)
                    sys.exit(1)
                n = sum(len(node.get("images", []))
                        for node in hist[pid].get("outputs", {}).values())
                print(f"[{tag}] SEG_DONE {n} frames in {time.time()-t0:.0f}s", flush=True)
                assert n == 7, f"expected 7 frames, got {n}"
                break
            if time.time() - t0 > 1200:
                print(f"[{tag}] TIMEOUT", flush=True)
                sys.exit(1)
    print("RIFE_SEG_DONE")


if __name__ == "__main__":
    main()
