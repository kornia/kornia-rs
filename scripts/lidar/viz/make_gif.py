#!/usr/bin/env python3
"""Join record.mjs frames into a looping GIF (needs Pillow).

    python3 make_gif.py FRAMES_DIR OUT.gif [--fps 12] [--width 720] [--colors 96]
"""

import argparse
from pathlib import Path

from PIL import Image


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("frames", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fps", type=float, default=12)
    p.add_argument("--width", type=int, default=720)
    p.add_argument("--colors", type=int, default=96)
    a = p.parse_args()

    files = sorted(a.frames.glob("*.png"))
    if not files:
        raise SystemExit(f"no PNG frames in {a.frames}")
    def load(f: Path) -> Image.Image:
        im = Image.open(f).convert("RGB")
        if im.width > a.width:
            im = im.resize((a.width, round(im.height * a.width / im.width)), Image.LANCZOS)
        return im

    # One palette for every frame and no dithering: unchanged pixels stay
    # identical between frames, so the GIF stores only what moved. Only the
    # indexed frames are kept in memory.
    picks = [load(files[k]) for k in (0, len(files) // 2, len(files) - 1)]
    w, h = picks[0].size
    sample = Image.new("RGB", (w, h * 3))
    for i, im in enumerate(picks):
        sample.paste(im, (0, h * i))
    palette = sample.quantize(colors=a.colors, method=Image.MEDIANCUT)
    frames = [load(f).quantize(palette=palette, dither=Image.NONE) for f in files]
    frames[0].save(a.out, save_all=True, append_images=frames[1:],
                   duration=round(1000 / a.fps), loop=0, optimize=True)
    print(f"{a.out}: {len(frames)} frames, {a.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
