# Making the README demo

The top of the [README](../../README.md) shows `mindmotion-replay.gif`: a recorded session played
through the live demo, made without a webcam by `scripts/make_replay_demo.py` (clip 2 below).

Below it is a live-demo block that is commented out. It shows the gesture app really clicking and
scrolling, which only a screen recording of you using it can show. It needs two files:

| File | What it shows | Where it goes |
|---|---|---|
| `docs/demo/mindmotion-demo.gif` | 8 to 10 seconds: one left click, one right click, one scroll. Plays by itself. | Committed to the repository. Keep it under 5 MB. |
| Walkthrough MP4 | 30 to 60 seconds: every gesture, from arming to pausing. | Uploaded to GitHub, not committed. Keep it under 10 MB. |

## Before you record

1. Do everything in the README section **Try the gesture app**, so the demo model and your pinch
   calibration exist.
2. Turn on Do Not Disturb, so no notifications appear in the video.
3. Use a clean browser window: no personal tabs, no bookmarks bar, no account names. A long
   public page (a Wikipedia article, for example) has links to click, a context menu to open and
   text to scroll.
4. Use even, front-facing light, as when you recorded your data.
5. Decide whether your face appears. In live mode the app window shows the camera image. If you
   would rather not show it, keep the replay GIF (clip 2) as the only demo.

## Clip 1: the gesture app, live

Put the browser window next to the app window. The app window opens at the top left (set by
`window.position` and `window.scale` in `app.yaml`). Start the app:

```
python -m src.app.run_app --participant P01 --live
```

Clicks land where the cursor is, so keep the cursor over the browser. Moving the mouse into a
screen corner stops the app.

Record with macOS: press **Cmd+Shift+5**, choose **Record Selected Portion**, drag the frame
around both windows and click **Record**. Stop with the stop button in the menu bar. The `.mov`
file is saved to the Desktop.

What to show, in this order:

1. Open palm for 1 second: the status bar changes from `PAUSED` to `ARMED - LIVE`.
2. Left click a link (quick thumb and index pinch).
3. Go back, then right click (quick thumb and middle pinch): the context menu opens. Left click
   an empty area to close it.
4. Scroll down the page and back up (index and middle finger up, then like a joystick).
5. Pinch while moving your hand: nothing is clicked, because the click gate in the status bar
   stays below its threshold. This is the Midas-touch guard, the point of the project.
6. Open palm again: `PAUSED`.

For the GIF, use the best 8 to 10 seconds of steps 2 to 4.

## Clip 2 (no face, no webcam): a recorded session with predictions

This is how `mindmotion-replay.gif` was made. It needs your recordings in `data/raw/` and the demo
model (`python -m src.demo.train_demo`), and opens no window:

```
python -m scripts.make_replay_demo --replay data/raw/P01_S2_<date>.parquet --start 2 --end 25.5 --gif docs/demo/mindmotion-replay.gif
python -m scripts.make_replay_demo --replay data/raw/P01_S2_<date>.parquet --start 2 --end 91 --mp4 docs/demo/mindmotion-replay.mp4
```

`--start` and `--end` are seconds from the start of the session. The first command makes the
README GIF (23.6 s: scroll, move, left click, idle, then move and right click). The second makes
an 89-second MP4 with all 8 intents (H.264, about 7 MB), ready to upload; Git ignores MP4 files
in this folder. Both print the scores for the whole session that the README's Results section
quotes.

A replay draws the hand and face landmarks on a black background, without the camera image, and
shows the true step next to the predicted intent. Use a **sequence-task** session (`S2` for
P01): `train_demo` trains the intent model on prompted trials only, so it has never seen a
sequence-task session. A prompted-trial session was part of its training data and would look
better than it is.

## Convert the recordings

Install ffmpeg once:

```
brew install ffmpeg
```

**The GIF.** `-ss` is where the clip starts and `-t` how long it lasts, both in seconds:

```
ffmpeg -ss 12 -t 9 -i ~/Desktop/walkthrough.mov -vf "fps=12,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse" -loop 0 docs/demo/mindmotion-demo.gif
```

If it is larger than 5 MB, use `fps=10` or `scale=640:-1`.

**The MP4.** Browsers only play H.264 video. Screen recordings need converting to keep them under
10 MB. Files saved by `live_demo --record` need converting too, because it writes the `mp4v`
format, which browsers do not play (`make_replay_demo` already writes H.264 on macOS):

```
ffmpeg -i ~/Desktop/walkthrough.mov -vf "scale=1280:-2" -c:v libx264 -crf 28 -preset slow -pix_fmt yuv420p -an -movflags +faststart ~/Desktop/mindmotion-walkthrough.mp4
```

`-an` removes any sound. If the file is still larger than 10 MB, raise `-crf` to 30 or 32.

## Put them in the README

1. Copy the GIF to `docs/demo/mindmotion-demo.gif` and commit it.
2. Upload the MP4: on github.com, open `README.md`, click the pencil to edit it, and drag the
   MP4 into the editor. GitHub uploads it and inserts a `https://github.com/user-attachments/assets/...`
   link. Put that link in place of the `REPLACE-WITH-THE-UPLOADED-VIDEO-ID` line.
3. In the same edit, delete the comment lines around the demo block (the `<!--` line, the two
   instruction lines below it and the `-->` line), then commit.
4. Once the live GIF is in, move the replay GIF and its caption down into the README's Results
   section, next to the scores it illustrates, so the live clip is the first thing people see.
5. Open the repository in a private browser window, signed out, and check that the GIFs and the
   video play.

The replay MP4 can be uploaded the same way (step 2) if you want a longer, face-free video in the
README as well.

## If something goes wrong

| Problem | Fix |
|---|---|
| Live clicks do nothing on macOS | Allow Terminal under System Settings → Privacy & Security → Accessibility, then restart the app. |
| `--record` saved an empty or very short file | The video size is fixed from `demo.display_height` and `demo.panel_width` in `config.yaml`, assuming a 16:9 camera. Frames of another size are dropped without an error. Use a screen recording instead. |
