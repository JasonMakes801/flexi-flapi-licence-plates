# Licence plate redaction with Flexi and FLAPI

Sample project for a Baselight 7.0.4 tutorial: find licence plates across the
selected shots and cover them with a mosaic the colourist can still adjust.

- **Flexi** finds the plates. `effect/plate_redact` is a Flexi effect (detection
  only): a MobileNetV3 Faster R-CNN finds plates, a small corner model fits their
  four corners, and the results go out as frame metadata.
- **FLAPI** does the rest. `flapi/plate_redact_menu.py` is an App Script that adds
  **Cover Licence Plates** to the Shots view. It scans the selected shots with
  `FrameAnalysis` (about five frames a second), tracks and smooths each plate,
  and inserts a generated shader per shot with the track built in. Shots without
  plates are left alone.
- **Baselight** renders the cover. The shader's controls (Offset, Padding, Blocks
  Across, Feather, Opacity, Hold Before / After, Overlay) are keyframeable.

Status: work in progress, private until the tutorial is published.

## Needs

- Baselight 7.0.4 (macOS or Linux)
- `ffmpeg`, to transcode the footage

## Running it (current, manual steps)

1. **Footage.** `footage/fetch.sh` downloads the six clips from their sources
   (Pexels, Mixkit: see `footage/clips.json`). Transcode them to 1080p ProRes 422
   at 29.97 with timecode before adding them to a scene: the H.264 originals carry
   no frame count, so Baselight can't place them.
2. **Weights.** Download `plate-redact-weights-v1.zip` from this repo's Releases and
   unzip it into `effect/plate_redact/weights/`.
3. **Effect.** Copy `flexi.py` into `effect/plate_redact/` from any Flexi effect
   installed with Baselight (it is FilmLight's file, so it isn't in this repo), then:
   `fl-install-flexi-effect -f effect/plate_redact/com.fullstate.plate_redact.v5.flexi`
   (on Linux, with `sudo` and `-t /vol/.support/flexi`).
4. **Script.** Copy `flapi/plate_redact_menu.py` to Baselight's scripts folder
   (`/Library/Application Support/FilmLight/scripts` on macOS) and reload scripts.
5. In Baselight, add the clips, select the shots, and choose **Cover Licence Plates**.
   After editing a shot, run it again on that shot: earlier detections are reused.

## Layout

- `effect/`: the Flexi effect
- `flapi/`: the App Script
- `footage/`: clip list and download script
- `train/`: how the models were made (Open Images, SAM 2.1 teacher labels, distillation)
- `experiments/`: approaches that didn't make it (see its README)

## Credits

Footage: Pexels and Mixkit contributors, see `footage/clips.json`. Detector training
data: Open Images V7 "Vehicle registration plate" (annotations CC BY 4.0, images
mostly CC BY 2.0). Models start from torchvision's COCO and ImageNet weights. Corner
labels made with SAM 2.1 (Apache 2.0), via FilmLight's SAM Flexi effect.
