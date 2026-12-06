"""Draw the README's figures: python tools/readme_figures.py [folder]

Saves the scorecard of the built-in LastValueForecaster as docs/images/scorecard.png
and runs the README's "Look closer at one row" examples, saving each
figure as docs/images/readme-*.png (or into the folder given). Rerun it whenever
the plots change style.

The scorecard is the first picture on the home page and the README, so it is
saved with 256 colours: about a third of the size, and it looks the same.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from timegym import LastValueForecaster, Pipeline

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/images")
folder.mkdir(parents=True, exist_ok=True)
pipeline = Pipeline(LastValueForecaster())


def save(figure, name):
    figure.savefig(folder / name, dpi=110, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {folder / name}")


def save_with_256_colours(path):
    """Re-save an opaque PNG with a palette of 256 colours."""
    with Image.open(path) as image:
        small = image.convert("RGB").quantize(256)
        dpi = image.info.get("dpi", (72, 72))
    small.save(path, optimize=True, dpi=dpi)


pipeline.run().scorecard.save(folder / "scorecard.png")
save_with_256_colours(folder / "scorecard.png")
print(f"Saved {folder / 'scorecard.png'}")
trend = pipeline.run(["trend"], instances=3, keep_data=True)
save(trend.plot_forecasts(), "readme-trend-forecasts.png")
save(
    pipeline.run(["trend"], instances=20).plot_errors(metric="mse"),
    "readme-trend-errors.png",
)
