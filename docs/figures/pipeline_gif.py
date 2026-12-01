"""Renders docs/pipeline.gif from docs/figures/pipeline.html, one frame per step.

    uv run --with pillow python docs/figures/pipeline_gif.py

Needs Google Chrome (headless). Each step is a URL (`?step=N`); frames are captured, given a
duration, and assembled with one shared palette so the colours do not flicker between frames.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "pipeline.html"
OUTPUT = HERE.parent / "pipeline.gif"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SIZE = (1280, 640)
STEPS = 14  # the length of STEPS in pipeline.html
SECONDS = {0: 3.0, 13: 5.0}  # the overview frames stay longer
DEFAULT_SECONDS = 2.6
RENDER_TIMEOUT_S = 60


def capture(step: int, directory: Path) -> Image.Image:
    target = directory / f"step-{step:02d}.png"
    subprocess.run([CHROME, "--headless=new", "--hide-scrollbars", "--allow-file-access-from-files", "--virtual-time-budget=1500",
                    f"--window-size={SIZE[0]},{SIZE[1]}", f"--screenshot={target}", f"{SOURCE.as_uri()}?step={step}"],
                   check=True, capture_output=True, timeout=RENDER_TIMEOUT_S)
    return Image.open(target).convert("RGB")


def main() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        frames = [capture(step, Path(scratch)) for step in range(STEPS)]
    palette = frames[-1].quantize(colors=128, method=Image.Quantize.MEDIANCUT)  # the last frame shows every colour
    gif = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    durations = [int(1000 * SECONDS.get(step, DEFAULT_SECONDS)) for step in range(STEPS)]
    gif[0].save(OUTPUT, save_all=True, append_images=gif[1:], duration=durations, loop=0, optimize=True)
    print(f"{OUTPUT.relative_to(HERE.parent.parent)}: {len(gif)} frames, {sum(durations) / 1000:.0f} s, {OUTPUT.stat().st_size / 1e6:.2f} MB", file=sys.stderr)


if __name__ == "__main__":
    main()
