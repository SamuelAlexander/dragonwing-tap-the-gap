#!/usr/bin/env python3
"""A tiny label on footage, such as "Slowed down".

    python scripts/label.py IN.mp4 OUT.mp4 "Slowed down"
    python scripts/label.py IN.png OUT.png "Slowed down"

1.5 % of the short side, white at 60 % with a soft shadow, no box, bottom left. It is for what a picture needs to say, such as a changed
speed. Where the footage comes from is said in the text around it, not on the picture.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT = Path.home() / "Projects/studio/brand/fonts/Montserrat-SemiBold.ttf"


def layer(size, text):
    """A see-through picture, `size` = (width, height), holding only the label."""
    short = min(size)
    size_px, pad = max(10, round(short * 0.015)), round(short * 0.022)
    font = ImageFont.truetype(str(FONT), size_px) if FONT.exists() else ImageFont.load_default(size_px)
    at = (pad, size[1] - pad)
    shade = Image.new("L", size)
    ImageDraw.Draw(shade).text(at, text, font=font, anchor="ls", fill=150)
    out = Image.new("RGBA", size, (0, 0, 0, 0))
    out.putalpha(shade.filter(ImageFilter.GaussianBlur(short * 0.003)))
    words = Image.new("RGBA", size, (255, 255, 255, 0))
    ImageDraw.Draw(words).text(at, text, font=font, anchor="ls", fill=(255, 255, 255, 153))
    return Image.alpha_composite(out, words)


def stamp(img, text):
    return Image.alpha_composite(img.convert("RGBA"), layer(img.size, text)).convert("RGB")


def video(src, dst, text):
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", src], check=True, capture_output=True, text=True).stdout
    size = tuple(int(v) for v in probe.strip().split(",")[:2])
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-i", src, "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{size[0]}x{size[1]}",
                           "-i", "-", "-filter_complex", "[0:v][1:v]overlay=eof_action=repeat", "-an", "-c:v", "libx264", "-crf", "16",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst], stdin=subprocess.PIPE)
    ff.communicate(np.asarray(layer(size, text)).tobytes())
    if ff.returncode:
        raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    src, dst, text = sys.argv[1:4]
    if Path(src).suffix.lower() in (".png", ".jpg"):
        stamp(Image.open(src), text).save(dst, quality=93)
    else:
        video(src, dst, text)
    print(dst)
