#!/bin/zsh
# launchd wrapper for ComfyUI (LaunchAgent: com.amano.comfyui).
#
# Why ComfyUI is started through a loopback SSH session:
#   Several of ComfyUI's model directories are symlinks into external
#   volumes (/Volumes/WorkDrive etc.). A process spawned directly by
#   launchd has no TCC grant for external volumes on this machine: the
#   Homebrew Python.app binary blocks indefinitely in open()/scandir
#   while ComfyUI scans the model folders at startup (verified
#   2026-11-15; /usr/bin/python3 gets a fast EPERM instead). Processes
#   running inside an sshd session inherit the TCC responsibility of
#   sshd-keygen-wrapper, which holds Full Disk Access here, and can
#   read those volumes - this is also how ComfyUI was always started
#   by hand (detached, from an SSH shell).
#   So this agent keeps a loopback ssh session open with ComfyUI in
#   the foreground inside it. If ComfyUI dies, ssh exits, this wrapper
#   exits, and launchd KeepAlive starts everything again.
#   Simplification path: if Python.app is ever granted Full Disk
#   Access in System Settings, this wrapper can be removed and the
#   plist can exec /Users/Shared/amano-work/ComfyUI/venv/bin/python directly.
KEY="$HOME/.ssh/comfyui-loopback"
TARGET="amano@127.0.0.1"
SSHCMD=(/usr/bin/ssh -i "$KEY" -o BatchMode=yes -o StrictHostKeyChecking=accept-new)

cleanup() {
  # Kill the ComfyUI instance inside the ssh session (orphan sweep).
  "${SSHCMD[@]}" -o ConnectTimeout=5 "$TARGET" "pkill -f 'main.py --port 8188'" 2>/dev/null
}
trap cleanup EXIT
trap "exit 0" TERM INT HUP

echo "[wrapper] $(date '+%Y-%m-%d %H:%M:%S') starting ComfyUI via loopback ssh"
cleanup
sleep 1
"${SSHCMD[@]}" -o ServerAliveInterval=15 -o ServerAliveCountMax=4 "$TARGET" \
  "cd /Users/Shared/amano-work/ComfyUI && exec /Users/Shared/amano-work/ComfyUI/venv/bin/python main.py --port 8188 >> /tmp/comfyui-haru.log 2>&1" &
wait $!
STATUS=$?
echo "[wrapper] $(date '+%Y-%m-%d %H:%M:%S') ssh exited status=$STATUS; sweeping orphans and exiting for launchd restart"
exit $STATUS
