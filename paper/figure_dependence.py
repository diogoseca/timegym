"""A shuffle that breaks every sample path and that step-by-step scores cannot see.

The sampled futures are drawn for the figure from one random walk. The right panel plots
the Study 1 record: the change of three scores as the shuffled share grows.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from vector_canvas import Canvas
from figure_common import BAND, BLACK, BLUE, GREEN, MUTED, ORANGE
from figure_common import Axes, _digest, _json, _sources

HORIZON, SAMPLES, DRAWN, SEED = 24, 200, 5, 4
SCORES = (("crps", "CRPS", BLUE, "circle", False), ("variogram", "variogram score", GREEN, "triangle", (4, 1.6)),
          ("energy", "energy score", ORANGE, "square", (2, 1.6)))
STYLES = ((BLUE, False), (ORANGE, (4, 1.6)), (GREEN, (1.6, 1.4)), (BLACK, False), (MUTED, (4, 1.6)))


def build_dependence(root: Path):
    """Sample paths before and after the shuffle, and what each score makes of it."""
    root = Path(root)
    results_path = root / "experiments/results/results.json"
    results = _json(results_path)
    # The supplement records the digest of the original pilot it extends.
    if _digest(results_path) != _json(root / "experiments/results-v2/manifest.json")["original_pilot_results_sha256"]:
        raise ValueError("Pilot results no longer match the supplement's recorded digest")

    rng = np.random.default_rng(SEED)
    paths = np.cumsum(rng.standard_normal((SAMPLES, HORIZON)), axis=1)
    shuffled = np.column_stack([rng.permutation(paths[:, step]) for step in range(HORIZON)])
    np.testing.assert_array_equal(np.sort(paths, axis=0), np.sort(shuffled, axis=0))

    canvas = Canvas(width=448, height=170)
    top, height, width = 32, 108, 124
    steps = np.arange(1, HORIZON + 1)
    low, high = np.quantile(paths, [.05, .95], axis=0)
    limit = float(np.ceil(max(np.abs(paths[:DRAWN]).max(), np.abs(shuffled[:DRAWN]).max(), high.max(), -low.min())))
    jumps = {}
    for index, (values, title, note) in enumerate((
            (paths, "Sampled futures, as drawn", "each path wanders, as the series does"),
            (shuffled, "Each step shuffled", "same values at every step, no real path"))):
        x0 = 16 + index * (width + 14)
        canvas.text(x0, 7, title, size=8.4, weight="bold")
        canvas.text(x0, 19, note, size=6.6, color=MUTED)
        axes = Axes(canvas, (x0, top, width, height), (.5, HORIZON + .5), (-limit, limit))
        canvas.polygon(axes.points(steps, high) + axes.points(steps[::-1], low[::-1]), fill=BAND)
        axes.ygrid((-10, 0, 10), labels=index == 0)
        for row, (color, dash) in zip(values[:DRAWN], STYLES):
            canvas.polyline(axes.points(steps, row), color=color, width=.95, dash=dash)
        axes.xaxis((1, 8, 16, 24), label="steps ahead")
        jumps[title] = float(np.sqrt(np.mean(np.diff(values, axis=1) ** 2)))

    x0 = 322
    canvas.text(x0 - 14, 7, "What the scores notice", size=8.4, weight="bold")
    canvas.text(x0 - 14, 19, "score increase, with 95% interval", size=6.6, color=MUTED)
    axes = Axes(canvas, (x0, top, 80, height), (-.06, 1.06), (-.008, .108))
    axes.ygrid((0, .05, .1))
    axes.xaxis((0, .5, 1), lambda value: f"{value:.0%}", label="share of samples shuffled")
    summary = results["dependence_summary"]
    plotted = {}
    offsets = {"crps": 0, "variogram": -1.6, "energy": 1.6}
    for key, label, color, shape, dash in SCORES:
        strengths = sorted(summary, key=float)
        points = [(axes.x(float(s)) + offsets[key], axes.y(summary[s][key]["mean"])) for s in strengths]
        canvas.polyline(points, color=color, width=1.2, dash=dash)
        for (x, y), s in zip(points, strengths):
            lower, upper = summary[s][key]["ci95"]
            if upper - lower > 1e-9:
                canvas.line(x, axes.y(lower), x, axes.y(upper), color=color, width=.8)
            canvas.marker(x, y, shape, r=2.1, color=color)
        plotted[key] = {s: summary[s][key] for s in strengths}
    for key, label in (("energy", "energy"), ("variogram", "variogram"), ("crps", "CRPS")):
        canvas.text(axes.x(1.06) + 2, axes.y(summary["1.0"][key]["mean"]), label, size=7, weight="bold")

    metadata = {
        "purpose": "Paths change and every step's samples stay the same; the scores are the Study 1 record",
        "illustration": {"process": "random walk, unit shocks", "samples": SAMPLES, "drawn": DRAWN, "seed": SEED,
                         "band": "5% to 95% of the samples at each step, identical in both panels",
                         "root_mean_square_step": jumps},
        "study_1_scores": plotted,
        "sources": _sources(root, ["experiments/results/results.json", "experiments/results-v2/manifest.json"]),
    }
    return canvas, metadata
