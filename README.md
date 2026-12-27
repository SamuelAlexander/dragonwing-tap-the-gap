# Tap the Gap: show the part somebody forgot

Film an assembly step once. If the next person skips the part, a see-through copy of it flies to where it belongs.

**Author:** Samuel Alexander  
**Hardware:** Qualcomm Dragonwing IQ-9075 EVK, Ubuntu 24.04  
**Software:** Python, LiteRT, OpenCV  
**Model:** DINOv2 ViT-S/14, float, no training  
**Difficulty:** Intermediate  
**Time:** About 10 minutes, once the board is set up  
**No board yet?** Step 1 needs just a CPU, and runs slower there  
**Repository:** https://github.com/SamuelAlexander/dragonwing-tap-the-gap

![A worker in an orange glove brings the cover of a gearbox while a gear still lies in the tray. A see-through copy of the gear rises out of the tray and settles on the empty pin. Then the worker fits the real gear there and the see-through copy goes away](images/hero.gif)

*The see-through gear is the app's: it watched this clip on the board and decided when to show it. The workbench video is AI-generated.*

## The problem

A planetary gearbox carries its load on several small gears at the same time. Leave a gear out, close the cover, and nothing looks wrong from outside. The gears that are left take the extra load.

Cameras can check for this, but the usual way is slow to set up: collect pictures of every step, label them, train a model, and do it again when the product changes. I wanted to know how far you get with a single video of somebody doing it right, and no training at all.

There's a second half to it. "Step 4 failed" on a screen doesn't help much when you're holding the cover. So the app shows the missing part itself, in the place where it should be.

## How it works

**Teach.** Fit the part in front of a fixed camera, once.

![Blue gloves pick a steel gear out of a blue tray and fit it on the last empty pin of the gearbox](images/teach.gif)

*This 5 second clip is all the teaching the app gets. It is AI-generated.*

**Compare.** The app takes the first still picture and the last one and asks the model where they differ. Two places stand out: the tray, where the gear was, and the pin, where it is now. The place that changed first is where the part came from. Then it cuts the gear out of the first picture.

![The picture goes dark and two groups of squares light up, over the tray and over the pin. Then the gear is cut out and moves along an arc from the tray to the pin](images/compare.gif)

*Each square is a patch the model compares, brighter where the two pictures differ more. A few stray squares light up on the bench; they are too weak to count. The workbench pictures are AI-generated.*

**Watch.** From then on it looks only at those two places. Does the pin look more like *before*, or more like *after*?

![Five close pictures of the pin. Two from the teaching clip: before, with an empty pin, and after, with the gear on. Three from a later build: missing, cannot tell while a hand is in the way, and done](images/what-it-compares.png)

*Comparing with both pictures helps with light and color. The later clips are cooler in color, the skipped one darker and the repair brighter than the teaching clip, and the answers still hold. All the close-ups come from AI-generated clips.*

**Show.** An empty pin alone is no mistake, because every build starts with one. The app speaks up only when three things hold for about a second: the pin is empty, the gear still lies in the tray, and something else on the bench has changed since the build began. Here that's the cover coming in.

![The cover comes in. Yellow boxes mark the pin as empty and the gear as unused. The see-through gear rises, crosses over and drops onto the pin, in slow motion](images/skip.gif)

*Slowed down so you can follow it. The boxes are drawn for the video; the app shows only the gear. The workbench video is AI-generated.*

When a hand reaches the pin, the see-through gear steps aside. The alert ends once the app has seen the real gear in place three looks in a row.

## Step 1: run it on your own computer

You need Python 3.12, 3.13 or 3.14, on Linux (Ubuntu 24.04 has 3.12; add `sudo apt install python3-venv`) or on a Mac with Apple silicon and macOS 15 or newer. The Mac's own `python3` is too old: run `brew install python@3.12` and write `python3.12` instead of `python3` in the third line below. I tested this step with Python 3.12 on a Mac and on the board's own CPU. The three clips are in `samples/`, the model is a download of 88 MB.

```bash
git clone https://github.com/SamuelAlexander/dragonwing-tap-the-gap.git
cd dragonwing-tap-the-gap
python3 -m venv venv
venv/bin/pip install ai-edge-litert==2.5.0 opencv-python-headless==5.1.0.95 numpy==2.5.5
mkdir -p models
curl -fL -o models/dinov2_vits14_448x448_float.tflite \
  https://github.com/SamuelAlexander/dragonwing-tap-the-gap/releases/download/v1.0/dinov2_vits14_448x448_float.tflite
venv/bin/python scripts/gap_run.py --teach samples/teach.mp4 \
  --watch samples/skip.mp4 samples/repair.mp4 --out out --backend cpu
```

To check the download, `shasum -a 256 models/*.tflite` should start with `8db24b6e3b01`.

It prints a line per look: the clip, the frame, what it says about the pin, and what it says about the tray. These are lines from my run on the board's NPU. On its CPU and on my Mac all 80 looks gave the same answers, with scores at most 0.009 apart. A look took 0.7 s on the board's CPU instead of 0.14 s.

```
skip.mp4 36 missing -0.723 | missing -0.922 | 0.214
skip.mp4 39 missing -0.722 | missing -0.918 | 0.247 GHOST
...
repair.mp4 204 cannot tell 0.435 | done 0.483 | 0.006 GHOST
repair.mp4 207 done 0.748 | cannot tell 0.426 | 0.004 GHOST
...
repair.mp4 213 done 0.792 | done 0.46 | 0.004
```

For the tray, `missing` means the step hasn't happened: the gear is still there. `GHOST` means the alert is on. Open `out/app.mp4` to see it:

![The app's own picture: the cover hangs over the gearbox, the real gear lies in the tray and the see-through gear sits on the empty pin](images/step-1.jpg)

*Three seconds in, you should see this. No boxes and no text: only the part that's missing. The workbench video is AI-generated.*

## Step 2: run it on the board's NPU

Set up the board with [Qualcomm's guide](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/set-up-the-device) if you haven't yet. The NPU is reached through Qualcomm's QNN delegate. It's in the package `qairt-libs`, which comes along when you install the QNN runtime from Qualcomm's package archive:

```bash
ls -l /usr/lib/libQnnTFLiteDelegate.so      # already there? skip the next two lines
sudo apt-add-repository -y ppa:ubuntu-qcom-iot/qcom-ppa
sudo apt install -y libqnn1
```

I ran version 2.46. The archive now offers 2.49, which I haven't tested.

Then repeat Step 1 on the board, with the last word changed:

```bash
venv/bin/python scripts/gap_run.py --teach samples/teach.mp4 \
  --watch samples/skip.mp4 samples/repair.mp4 --out out --backend npu
```

The first start takes about half a minute, while the NPU prepares the model. After that the result is cached.

Here is my run on the board, both clips back to back:

![A line chart over 10 seconds. The answer for the pin stays at missing for 7 seconds, turns to cannot tell for about a second while the hand is over it, then to done. A bar shows the see-through gear on screen from 1.6 to 7.4 seconds](images/session.png)

*The answers in the chart are from the board's log. The two clips it watched are AI-generated.*

| | Result |
|---|---|
| Skipped gear, 5 s clip | "missing" in 40 of 40 looks; gear shown after 1.6 s |
| Repair, 5 s clip | "done" in 11 of 11 looks once the gear is on; never "missing" again |
| Hand over the pin | "cannot tell" in 10 looks |
| Where the see-through gear lands | 4 pixels off, in a picture 1280 pixels wide, measured against my 3D scene |
| Time for a look | 138 ms, both places together |

A look is two runs of the model plus the comparing around it. At that speed the board can look about 7 times a second. My test looked 8 times per second of video, so it ran a little slower than live.

## Step 3: teach it your own part

Record two clips with the camera fixed, the light constant, and the same view in both:

1. **The teaching clip.** Lay the part in view, away from its place. Hands out of the picture, fit the part, hands out again. Start and end with a second of nothing moving.
2. **A build to watch.** Lay the part in the same spot, leave it there and start on the next step.

```bash
venv/bin/python scripts/gap_run.py --teach my-teach.mp4 --watch my-build.mp4 --out out --backend npu
```

Look at `out/part.png` first: it holds the cut-out part. If it is ragged, the part probably looks too much like what it lies on.

**Gotcha:** the wait is counted in frames, at 24 a second, and the app loads a whole clip into memory. Keep clips short, and convert both to the same size first. This needs ffmpeg (`sudo apt install ffmpeg`, or `brew install ffmpeg` on a Mac):

```bash
ffmpeg -i teach.mov -an -vf scale=1280:-2,fps=24 my-teach.mp4
ffmpeg -i build.mov -an -vf scale=1280:-2,fps=24 my-build.mp4
```

## Where the clips come from

I have no gearbox line, and no spare gearbox. So I built the scene as a plain 3D render, which fixes the camera and every movement, and had a video model paint over it.

![A line sweeps across the picture. On the left a plain gray 3D render of the gearbox and the cover, on the right the same moment in steel, blue plastic and knitted glove](images/made.gif)

*Same moment, same camera. The render is mine, in Blender. The painted version is from HappyWan, at $1.00 for 5 seconds.*

The app gives the same answers on the plain render: "missing" in all 40 looks, and "done" in all 11 looks after the repair. There I know every position exactly, and the see-through gear lands 7.9 pixels off. The painted clips follow the render closely but not perfectly, so the 4 pixels above are a rough figure. That is what these clips are good for: showing the idea and testing the logic. They can't tell you how often the app is right in a real workshop. For that you need real people.

## Does it work on real people?

Partly. The app's core question, before or after, was tested on recordings of real people building a small pneumatic cylinder under an overhead camera ([Fraunhofer Italia, MIT license](https://huggingface.co/datasets/fhi/piston-assembly-recordings)).

![Three overhead pictures of a cylinder being assembled. Two show a correct build, before and after the piston goes in. The third is another person's build, about to be closed with the cylinder still empty, marked missing](images/real-piston.png)

*This mistake is real: the piston was forgotten and the cover went on. The check has to catch it at this moment. Once the cover was on, the check for the cover said "done" in 7 of 7 cases, because the cover itself was fine.*

| Big parts, 5 people | Result |
|---|---|
| Missing parts found | 99.2 % of 1,552 checks |
| False alarms on fitted parts | 1 in 1,467 checks |
| "Cannot tell" | 0.9 % |

This test had help that the app in Step 1 doesn't have:

- The videos were lined up with each other first.
- I drew the build area by hand, so a hand on the mat couldn't be taken for a part. My first try had no such area, no smoothing and simpler scoring, and it missed many.
- The same pictures are compared with several teaching builds, so the checks aren't independent.
- I had scored these five people once with that first try, so they weren't fully unseen.

![A bar chart of missing parts found, for seven parts. The final version finds 92 to 100 percent of each. My first try found 53 to 97 percent](images/real-parts.png)

*The same recordings, before and after I drew the build area and reworked the scoring. The first try covers all eight people, the final test five of them.*

The tie rods did worst: 92 % of the missing ones were found, with 6 % false alarms.

The rule on top, with the tray, the one-second wait and the flying part, has only been tested on the generated clips.

## What it can't do

- **A wrong part can pass.** On pictures of juice bottles ([MVTec LOCO](https://www.mvtec.com/company/research/datasets/mvtec-loco)), a label with a different fruit was accepted in 83 % of the checks, and in all of them once the pictures were lined up. It answers "is something there", not "is it the right part".
- **The part has to lie the same way.** With pushpins in any position, 47 % of the good ones raised a false alarm.
- **The camera can't move.** When the bottles stood up to 100 pixels apart from picture to picture, false alarms on the lower label rose to 6 %. Lined up, they stayed under 1 %.
- **It sees only the surface.** No torque, no missing grease, nothing under a cover.
- **A single step per teaching clip,** and video files only. A live camera isn't built yet.

It's meant to help the person at the bench. Please don't use it to rate them.

## The two ends compared

![A line sweeps over the finished gearbox. Left of it is the last picture of the teaching clip, right of it the last picture of the repaired build](images/split.gif)

*Left, the gearbox as I taught it. Right, the build after the repair. The metal looks different because the video model painted each clip anew: both are AI-generated.*

## Credits

- **Inspired by** [Mukesh Sankhla's projection assembly station](https://www.hackster.io/Mukesh_Sankhla/edge-ai-powered-projection-assembly-guidance-inspection-d350b5) (Hackster, 10 December 2026), which checks each step with trained models and projects help onto the bench.
- **Before that:** Suzuki, Murase and Fujii projected recorded expert hands onto real objects (IUI 2016, [doi 10.1145/2876456.2879476](https://doi.org/10.1145/2876456.2879476)).
- **Model:** [DINOv2](https://github.com/facebookresearch/dinov2) by Meta, Apache-2.0, compiled with [Qualcomm AI Hub](https://aihub.qualcomm.com) (`scripts/export_dinov2.py`).
- **Real recordings:** Fraunhofer Italia piston assembly set, MIT license.
- **Hand in the render:** MPFB, the MakeHuman add-on for Blender.

Code: Apache-2.0. Licenses of the parts that aren't mine are in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
