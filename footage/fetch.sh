#!/bin/sh
# Download the tutorial's footage from its original sources (see clips.json).
# Saves into $MEDIA_DIR, or this folder if it isn't set.
set -e
cd "$(dirname "$0")"
MEDIA_DIR="${MEDIA_DIR:-$(pwd)}" python3 - <<'PY'
import json, os, subprocess
dest = os.environ["MEDIA_DIR"]
os.makedirs(dest, exist_ok=True)
for c in json.load(open("clips.json"))["clips"]:
    out = os.path.join(dest, c["id"] + ".mp4")
    if os.path.exists(out):
        print("have ", out); continue
    print("fetch", out)
    subprocess.run(["curl", "-sSL", "--retry", "3", "--retry-all-errors", "-A", "Mozilla/5.0", "-o", out, c["url"]], check=True)
PY
