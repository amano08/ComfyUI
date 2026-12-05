#!/bin/bash
cd ~/ComfyUI
W=~/ComfyUI/r10_work; O=~/ComfyUI/r11_work
echo "=== face out ==="
./venv/bin/python face_edit_r11.py $W/adopt_outR.png $O/cand_face_outR.png out 20261521 0.65
echo "=== face mid ==="
./venv/bin/python face_edit_r11.py $W/adopt_mid_b.png $O/cand_face_mid_b.png mid 20261531 0.62
echo "=== face deep ==="
./venv/bin/python face_edit_r11.py $W/adopt_deep_b.png $O/cand_face_deep_b.png deep 20261541 0.65
echo "=== kupaa hand ==="
./venv/bin/python hand_fix_r11.py 20261501 20261502
echo "=== guriR_b ==="
./venv/bin/python kf_fix_r11.py 20261601 20261611
echo "=== DRIVER_ALL_DONE ==="
