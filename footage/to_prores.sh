#!/bin/sh
# Convert the downloaded clips to 1080p ProRes 422 at 29.97, each with its own timecode.
# The H.264 originals carry no frame count, so the application can't place them.
# Reads $MEDIA_DIR, or this folder if it isn't set, and writes to prores/ inside it.
set -e
cd "${MEDIA_DIR:-$(dirname "$0")}"
mkdir -p prores
h=1
for f in *.mp4; do
  ffmpeg -nostdin -loglevel error -y -i "$f" -vf scale=1920:1080 -r 30000/1001 \
    -c:v prores_ks -profile:v 2 -pix_fmt yuv422p10le -an \
    -timecode "$(printf '%02d:00:00;00' $h)" "prores/${f%.mp4}.mov"
  echo "made prores/${f%.mp4}.mov"
  h=$((h + 1))
done
