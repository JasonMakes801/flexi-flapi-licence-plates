# Experiments

Earlier approaches, kept for reference. None of this is used by the effect or the script.

- `plate_quad.py`, `quad_reel.py`: OpenCV contour fit for plate corners. Replaced by the SAM 2 distilled corner model: corners jumped on bumpers, EU bands and glare.
- `mosaic.py`, `mosaic_reel.py`: perspective mosaic with seams, drawn in the effect. Replaced by the generated shader's broadcast mosaic.
- `blg_from_track.py`: writes a track into a template BLG as shape keyframes, for `Shot.insert_blg_stack`. Works, but edits an undocumented format.
- `make_shader.py`: first single-shot shader generator. Folded into `flapi/plate_redact_menu.py`.
- `probe/`: a Flexi effect that records what Baselight sends with each frame. Found that inputs carry ImageName and ImageFrame metadata.
- `probe_frameanalysis.py`, `test_analyse.py`: first FrameAnalysis tests.

They expect the helpers they import (`plate_quad`, `mosaic`) in this folder and the tutorial clips at `$MEDIA_DIR`.
- `plate_redact_headless.py`: the menu script's scan, tracking and shaders against flapid (:1984), without the GUI. Not working: on z8 (7.0.4.26614) flapid lists no Flexi effects or platforms, so headless use probably needs a running Baselight (:1985). Not pursued.
