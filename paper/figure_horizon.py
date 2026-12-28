"""How far ahead can anyone see? The answer key's exact band and error by step ahead.

Four rows of the scorecard at low noise. Every value is exact for the scenario drawn: the
mean and variance of the future given the history, with the generating rule known.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from vector_canvas import Canvas
from figure_common import AXIS, BAND, BLACK, GRAY, MUTED, UNAVOIDABLE
from figure_common import Axes, _sources, legend

ROWS = (
    ("seasonal", "Seasonal cycle", "forever: the shape repeats"),
    ("mean_reverting", "Mean reversion", "about ten steps"),
    ("cycles", "Irregular cycles", "a swing or two"),
    ("random_walk", "Random walk", "the current level, for a while"),
)
SEED, VISIBLE, HORIZON = 2, 36, 24
Z90 = 1.6448536269514722


def build_horizon(root: Path):
    """Top: one series, the answer key and its 90% band. Bottom: unavoidable error by step ahead."""
    from timegym.grid import scenario_grid

    cells = {cell.pattern: cell for cell in scenario_grid([key for key, *_ in ROWS], horizon=HORIZON)
             if cell.noise_sd == .5}
    canvas = Canvas(width=448, height=208)
    left, width, gap = 24, 92, 16
    top, height, lower, lower_height = 32, 72, 126, 38
    plotted = {}
    for index, (key, title, answer) in enumerate(ROWS):
        case = cells[key].scenario.generate(seed=SEED)
        history = case.task.history.to_numpy(dtype=float)[-VISIBLE:, 0]
        observed = case.observed.to_numpy(dtype=float)[:, 0]
        mean = np.asarray(case.reference.mean, dtype=float)[:, 0]
        variance = np.asarray(case.reference.variance, dtype=float).reshape(HORIZON, -1)[:, 0]
        spread = Z90 * np.sqrt(variance)
        x0 = left + index * (width + gap)
        canvas.text(x0, 7, title, size=8.4, weight="bold")
        canvas.text(x0, 19, answer, size=6.6, color=MUTED)
        shown = np.r_[history, observed, mean - spread, mean + spread]
        pad = .05 * np.ptp(shown)
        axes = Axes(canvas, (x0, top, width, height), (-VISIBLE + .5, HORIZON + .5),
                    (shown.min() - pad, shown.max() + pad))
        steps = np.arange(1, HORIZON + 1)
        canvas.polygon(axes.points(steps, mean + spread) + axes.points(steps[::-1], (mean - spread)[::-1]), fill=BAND)
        canvas.line(axes.x(.5), top, axes.x(.5), top + height, color=AXIS, width=.7, dash=True)
        for step, value in zip(range(-VISIBLE + 1, HORIZON + 1), np.r_[history, observed]):
            canvas.circle(axes.x(step), axes.y(value), r=.95, color=GRAY)
        canvas.polyline(axes.points(steps, mean), color=BLACK, width=1.3)
        canvas.line(x0, top + height, x0 + width, top + height, color=AXIS, width=.7)

        errors = Axes(canvas, (x0, lower, width, lower_height), (.5, HORIZON + .5), (0, 10.5))
        errors.ygrid((0, 5, 10), labels=index == 0)
        for step, value in zip(steps, variance):
            y = errors.y(value)
            canvas.rect(errors.x(step - .38), y, errors.x(step + .38) - errors.x(step - .38),
                        lower + lower_height - y, fill=UNAVOIDABLE)
        errors.xaxis((1, 8, 16, 24))
        plotted[key] = {"history": history.tolist(), "observed": observed.tolist(), "answer_key": mean.tolist(),
                        "unavoidable_mse": variance.tolist()}
    canvas.text(left, lower - 9, "Unavoidable squared error at each step ahead", size=7, color=MUTED)
    canvas.text(448, lower + lower_height + 20, "steps ahead", size=7, color=MUTED, align="right")
    legend(canvas, left, 201, [("dots", GRAY, "observed"), ("line", BLACK, "answer key"),
                               ("band", BAND, "90% of possible futures"),
                               ("band", UNAVOIDABLE, "unavoidable error")], size=7)
    metadata = {
        "purpose": "The answer key's exact conditional mean, band and variance by step ahead; not a study result",
        "scenario": "scenario_grid rows at low noise (sd 0.5), history length 120, horizon 24", "seed": SEED,
        "plotted": plotted, "sources": _sources(Path(root), ["paper/figure_horizon.py"]),
    }
    return canvas, metadata
