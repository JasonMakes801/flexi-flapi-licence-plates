# Covering licence plates with Flexi and FLAPI

Sample project for a Baselight and Daylight 7.0.4 tutorial: find licence plates across the
selected shots and cover them with a mosaic the colourist can still adjust.

- **Flexi** finds the plates. `effect/plate_finder` is a Flexi effect (detection
  only): a MobileNetV3 Faster R-CNN finds plates, a small corner model fits their
  four corners, and the results go out as frame metadata.
- **FLAPI** does the rest. `flapi/plate_cover_menu.py` is an app script that adds
  **Cover Licence Plates** to the Shots view. It scans the selected shots with
  `FrameAnalysis` (about five frames a second), tracks and smooths each plate,
  and inserts a generated shader per shot with the track built in. Shots without
  plates are left alone.
- **Baselight** renders the cover. The shader's controls (Offset, Padding, Blocks
  Across, Feather, Opacity, Hold Before / After, Overlay) are keyframeable.

## Run it yourself

Everything you need to do is here, in order.

You need **Baselight or Daylight 7.0.4**, on a Mac with Apple silicon or on Linux, and
**`ffmpeg`** to convert the sample footage. If you don't have the application, FilmLight's
web store has 14-day Mac trials of
[Baselight](https://www.filmlight.ltd.uk/store/fl_product/baselight-for-macos/) and
[Daylight](https://www.filmlight.ltd.uk/store/fl_product/daylight/).

### Before you start: ffmpeg

The footage scripts in step 6 use ffmpeg, which is free. To check whether you have it, run
`ffmpeg -version`.

macOS, with Homebrew (if you don't have Homebrew, get it from [brew.sh](https://brew.sh) first):

```sh
brew install ffmpeg
```

If you've just installed Homebrew, first run the commands it prints under "Next steps", or
your Terminal won't find `brew`.

Linux (Rocky): ffmpeg comes from the [RPM Fusion](https://rpmfusion.org/Configuration) repository.

```sh
sudo dnf install ffmpeg
```

### 1. Install FilmLight's Flexi effects

These provide the Python and PyTorch environment our effect runs in. They don't come with
the application. Download the 7.0.4 installer for your system (several GB) from
[filmlight.ltd.uk/flexi](https://www.filmlight.ltd.uk/flexi/).

- **macOS:** download `filmlight-flexi-effect-v7.0.4.26631.pkg` (Apple silicon) or the
  `_x86_64.pkg` (Intel), and open it.
- **Linux:** run the `.run` file as root, for example
  `sudo sh filmlight-flexi-effect-v7.0.4.26631.run`.

### 2. Get the code and the models

```sh
git clone https://github.com/JasonMakes801/flexi-flapi-licence-plates.git
cd flexi-flapi-licence-plates
curl -LO https://github.com/JasonMakes801/flexi-flapi-licence-plates/releases/download/v0.1/plate-redact-weights-v1.zip
unzip plate-redact-weights-v1.zip -d effect/plate_finder/weights
```

This makes a `flexi-flapi-licence-plates` folder inside the folder your Terminal is in,
usually your home folder. Run the rest of the commands from this folder.

### 3. Copy in FilmLight's `flexi.py`

Every Flexi effect needs this helper library. It belongs to FilmLight, so it isn't in this
repo, but step 1 installed a copy with each effect.

macOS:

```sh
cp "/Library/Application Support/FilmLight/flexi/effects/uk.ltd.filmlight.sam.v2/flexi.py" effect/plate_finder/
```

Linux:

```sh
cp /usr/fl/flexi/effects/uk.ltd.filmlight.sam.v2/flexi.py effect/plate_finder/
```

### 4. Install the effect

macOS (for Daylight, change Baselight to Daylight in the path):

```sh
/Applications/Baselight/Current/Utilities/Tools/fl-install-flexi-effect -f effect/plate_finder/com.fullstate.plate_finder.v1.flexi
```

Linux:

```sh
sudo fl-install-flexi-effect -f effect/plate_finder/com.fullstate.plate_finder.v1.flexi
```

Check that it installed (on Linux, `fl-flexi` is on the path):

```sh
/Applications/Baselight/Current/Utilities/Tools/fl-flexi check com.fullstate.plate_finder
```

It should end with "1 OK, 0 FAIL". If the application is already open, click **Reload
effects** in its Choose Flexi Effect dialog, or restart it.

If you see "a target work dir must be specified", `Current` points to a build older than
7.0.4. Install 7.0.4, or use its folder in place of `Current` (for example
`/Applications/Baselight/7.0.4.26775/...`).

### 5. Install the script

macOS:

```sh
mkdir -p ~/Library/Application\ Support/FilmLight/scripts
cp flapi/plate_cover_menu.py ~/Library/Application\ Support/FilmLight/scripts/
```

Linux (if your site has /vol/.support/scripts, use that instead):

```sh
sudo mkdir -p /usr/fl/scripts
sudo cp flapi/plate_cover_menu.py /usr/fl/scripts/
```

If the application is open, open Views > Scripts and choose **Reload Scripts** from the gear
menu. The log there should say "Loading script: ... plate_cover_menu.py" with no error after it.

### 6. Get the footage

Put the footage on your media drive, not in your home folder. On most Baselight and
Daylight systems that's under `/vol/images`, but check where yours is. Set `MEDIA_DIR` to a
folder there, then run the two scripts:

```sh
export MEDIA_DIR=/vol/images/licence-plates   # change to a folder on your media drive
footage/fetch.sh        # downloads six free clips from Pexels and Mixkit
footage/to_prores.sh    # converts them to ProRes
```

The ProRes files this makes in `$MEDIA_DIR/prores/` are the ones to add to your scene. You
can also skip this step and use your own shots.

### 7. Cover some plates

If you're new to Baselight or Daylight, these are the clicks. Each picture shows the step
above it.

**Make a job and a scene.** Job Manager opens when the application starts.

1. In the **Host** column, click **localhost**.
2. In the **Job** column, open the cog menu and choose **New Job**. Type a name, such as
   `licence_plates`, and click **Ok**.

   <img src="docs/images/step7-new-job.png" width="380" alt="The New Job dialog">

3. Click **New Scene** at the bottom of Job Manager. Type a scene name, then set
   **Working Format** to **HD 1920x1080** and **Working Frame Rate** to **29.97p** (not
   29.97i or 29.97i L). Leave **Working Colour Space** as it is, and click **Ok**.

   <img src="docs/images/step7-frame-rate.png" width="478" alt="The Working Frame Rate menu, with 29.97p">
   <img src="docs/images/step7-new-scene.png" width="478" alt="The New Scene dialog, filled in">

4. If you're asked to choose a format for the job's gallery, keep HD 1920x1080 and click
   **Ok**. The new scene opens behind Job Manager. Close Job Manager with the close button at its
   top left.

**Add the clips.**

5. From the **Views** menu, choose **FLUX Manage**. This is where you find media and add it to
   the scene.
6. Click through the folder columns to the `prores` folder inside your `MEDIA_DIR` from
   step 6 (for example `/`, then `vol`, then `images`, then `licence-plates`, then
   `prores`).
7. Click one of the six clips, press **Cmd+A** to select them all, and click **Append**
   (bottom right).

   <img src="docs/images/step7-flux-manage.png" alt="FLUX Manage with the six ProRes clips selected">

8. If you're asked **Change Container?**, click **Change Container**. Then close FLUX Manage
   by choosing **Views > FLUX Manage** again.

   <img src="docs/images/step7-change-container.png" width="559" alt="The Change Container dialog">

**Set the viewer for your screen.**

9. In the **Cursors** panel (bottom left), set **Viewing Colour Space** to **sRGB Display:
   2.2 Gamma / Rec.709**.

   <img src="docs/images/step7-viewing-colour-space.png" width="365" alt="Viewing Colour Space set to sRGB">

**Cover the plates.**

10. From the **Views** menu, choose **Shots**.
11. From the **Select** menu, choose **Select All Shots**.
12. In the Shots view, open the cog menu and choose **Cover Licence Plates**. It takes a
    couple of minutes on a MacBook Air.

    <img src="docs/images/step7-cover-menu.png" alt="The Shots view's menu, with Cover Licence Plates">

13. When it finishes, it tells you which shots it covered.

    <img src="docs/images/step7-result.png" width="792" alt="Covered plates in 4 of 6 shots">

The shots with plates now have a **Plate Cover** layer, and its controls adjust the cover.
Shots without plates are left alone. If you trim or slip a shot afterwards, select it and
run the command again. Earlier detections are reused.

To see the whole workflow before you start, watch the
[demo video](https://blog.filmlight.ltd.uk/media/hiding-licence-plates/figures/plate-redact-demo.mp4)
from the companion [blog post](https://blog.filmlight.ltd.uk/developers/hiding-licence-plates/).

## Layout

- `effect/`: the Flexi effect
- `flapi/`: the app script
- `footage/`: clip list, download and conversion scripts
- `train/`: how the models were made (Open Images, SAM 2.1 teacher labels, distillation)
- `experiments/`: approaches that didn't make it (see its README)

## Credits

Footage: Pexels and Mixkit contributors, see `footage/clips.json`. Detector training
data: Open Images V7 "Vehicle registration plate" (annotations CC BY 4.0, images
mostly CC BY 2.0). Models start from torchvision's COCO and ImageNet weights. Corner
labels made with SAM 2.1 (Apache 2.0), via FilmLight's SAM Flexi effect.

## Licence

The code is under the [MIT License](LICENSE). It doesn't cover FilmLight's `flexi.py` or the
footage, which have their own terms.
