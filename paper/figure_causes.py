"""Figure 1: one mean squared error with three causes, computed exactly.

Three forecasts of a daily cycle have the same expected squared error. In the first
the noise is large, in the second the model has no cycle, in the third the values
come out four hours late. The series and the forecasts are built for the figure.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from vector_canvas import Canvas
from figure_common import AVOIDABLE, AXIS, BLACK, BLUE, GRAY, INK, MUTED, UNAVOIDABLE
from figure_common import Axes, _sources, legend

PERIOD, HISTORY, HORIZON, LATE, SEED = 24, 72, 24, 4, 3
VISIBLE = 48
LOW_NOISE = 1.0
MISSED = 3.0  # avoidable error of the second and third forecasts
CASES = (
    ("noise", "Bad luck", "right model, very noisy series", "Nothing to fix"),
    ("flat", "The wrong model", "it knows nothing of daily cycles", "Change the model"),
    ("late", "A bug", "right model, values four hours late", "Fix the code"),
)


def build_causes(root: Path):
    """Same expected error, split by the answer key, and what a second implementation says."""
    from timegym import Scenario

    amplitude = float(np.sqrt(2 * MISSED))
    high_noise = float(np.sqrt(LOW_NOISE**2 + MISSED))
    canvas = Canvas(width=448, height=226)
    width, gap = 135, 20
    limit = 7.6
    plotted = {}
    for index, (key, title, note, action) in enumerate(CASES):
        sigma = high_noise if key == "noise" else LOW_NOISE
        scenario = Scenario("seasonal", history_length=HISTORY, horizon=HORIZON,
                            parameters={"mean": 0.0, "amplitude": amplitude, "period": PERIOD, "sigma": sigma})
        case = scenario.generate(seed=SEED)
        truth = np.asarray(case.reference.mean, dtype=float)[:, 0]
        history = case.task.history.to_numpy(dtype=float)[:, 0]
        observed = case.observed.to_numpy(dtype=float)[:, 0]
        # The cycle is deterministic, so the value four hours late is the cycle four steps earlier.
        times = np.arange(HISTORY, HISTORY + HORIZON)
        cycle = lambda t: amplitude * np.sin(2 * np.pi * t / PERIOD)
        phase = min(range(PERIOD), key=lambda s: float(np.abs(cycle(times + s) - truth).max()))
        np.testing.assert_allclose(cycle(times + phase), truth, atol=1e-9)
        forecast = {"noise": truth, "flat": np.zeros(HORIZON), "late": cycle(times + phase - LATE)}[key]
        avoidable = float(np.mean((forecast - truth) ** 2))
        unavoidable = sigma**2
        total = avoidable + unavoidable
        np.testing.assert_allclose(total, LOW_NOISE**2 + MISSED, rtol=1e-9)
        score = 100 * unavoidable / total

        x0 = index * (width + gap)
        canvas.text(x0, 8, title, size=9.5, weight="bold")
        canvas.text(x0, 20, note, size=7, color=MUTED)
        axes = Axes(canvas, (x0, 30, width, 78), (-VISIBLE - .5, HORIZON - .5), (-limit, limit))
        canvas.line(axes.x(-.5), 30, axes.x(-.5), 108, color=AXIS, width=.7, dash=True)
        canvas.line(x0, 108, x0 + width, 108, color=AXIS, width=.7)
        shown = np.r_[history[-VISIBLE:], observed]
        if np.abs(shown).max() > limit:
            raise ValueError("An observation of Figure 1 falls outside its panel")
        for step, value in zip(range(-VISIBLE, HORIZON), shown):
            canvas.circle(axes.x(step), axes.y(float(value)), r=.95, color=GRAY)
        canvas.polyline(axes.points(range(HORIZON), truth), color=BLACK, width=1.2)
        for step, value in enumerate(forecast):
            canvas.cross(axes.x(step), axes.y(value), r=1.35, color=BLUE, width=.75)

        # The error, split by the answer key.
        top, height = 126, 15
        if index == 0:
            canvas.text(x0, top - 6, "Mean squared error 4, split by the answer key", size=7, color=MUTED)
        share = unavoidable / total * width
        canvas.rect(x0, top, share, height, fill=UNAVOIDABLE)
        canvas.text(x0 + share / 2, top + height / 2, f"{unavoidable:g}", size=8, weight="bold", align="center")
        if avoidable > 1e-9:
            canvas.rect(x0 + share + 1, top, width - share - 1, height, fill=AVOIDABLE)
            canvas.hatch(x0 + share + 1, top, width - share - 1, height, gap=5, width=.7)
            centre = x0 + share + (width - share) / 2
            canvas.rect(centre - 8, top + 2.5, 16, height - 5, fill="#ffffff")
            canvas.text(centre, top + height / 2, f"{avoidable:g}", size=8, weight="bold", align="center")
        # The score and the comparison with a second implementation of the model.
        canvas.text(x0, 160, f"{score:.0f}", size=20, weight="bold", family="serif")
        canvas.text(x0 + (42 if score >= 99.5 else 29), 163, "out of 100", size=7, color=MUTED)
        agrees = key != "late"
        canvas.text(x0, 180, "second implementation:", size=7.2, color=MUTED)
        canvas.text(x0 + width, 180, "agrees ✓" if agrees else "differs ✗", size=7.2, weight="bold", align="right")
        canvas.text(x0, 195, action, size=9, weight="bold")
        plotted[key] = {"sigma": sigma, "unavoidable": unavoidable, "avoidable": avoidable, "score": score,
                        "history": history.tolist(), "observed": observed.tolist(), "answer_key": truth.tolist(),
                        "forecast": forecast.tolist()}
    legend(canvas, 0, 217, [("dots", GRAY, "observed"), ("line", BLACK, "answer key"),
                            ("crosses", BLUE, "forecast"), ("band", UNAVOIDABLE, "unavoidable"),
                            ("hatched", AVOIDABLE, "avoidable")], size=7, gap=13)
    metadata = {
        "purpose": "One expected squared error with three causes; an illustration built for the figure, not a result",
        "construction": f"daily cycle of amplitude sqrt(6), period {PERIOD}; a flat forecast misses 3, and so does "
                        f"the same cycle {LATE} steps late, because 2 sin(pi/6) = 1",
        "seed": SEED, "plotted": plotted, "sources": _sources(Path(root), ["paper/figure_causes.py"]),
    }
    return canvas, metadata
