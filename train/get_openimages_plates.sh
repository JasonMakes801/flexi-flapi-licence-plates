#!/bin/sh
# Download every Open Images image that has a "Vehicle registration plate" box
# (class /m/01jfm_), with only the plate annotations. Annotations: CC BY 4.0.
# Images: CC BY 2.0 per image (credits in the *-plates.csv files' ImageIDs).
#   DATA_DIR=/vol/images/plate-redact/openimages ./get_openimages_plates.sh
set -e
DATA_DIR="${DATA_DIR:-./openimages}"
CLASS=/m/01jfm_
mkdir -p "$DATA_DIR" && cd "$DATA_DIR"
fetch_csv() {  # split url
    [ -s "$1-plates.csv" ] && return
    curl -sS "$2" | awk -F, -v c="$CLASS" 'NR==1 || $3==c' > "$1-plates.csv"
}
fetch_csv train      https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv
fetch_csv validation https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv
fetch_csv test       https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv
for split in train validation test; do
    mkdir -p "images/$split"
    tail -n +2 "$split-plates.csv" | cut -d, -f1 | sort -u |
      xargs -P 32 -I{} sh -c '[ -s "images/'"$split"'/{}.jpg" ] || curl -sS -f -o "images/'"$split"'/{}.jpg" "https://open-images-dataset.s3.amazonaws.com/'"$split"'/{}.jpg"'
    echo "$split: $(ls images/$split | wc -l) images, $(($(wc -l < $split-plates.csv)-1)) boxes"
done
