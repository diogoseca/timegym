"""Four bugs that raise no error: the first seasonal test case of Study 2 under each planted bug.

The forecasts are the ones saved with the study. The history is generated again from the
recorded seed, and the saved errors must match it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from vector_canvas import Canvas
from figure_common import AXIS, BLACK, BLUE, GRAY, MUTED, ORANGE
from figure_common import Axes, _json, _sources, legend

BUGS = (
    ("reverse_prediction_lags", "Lags read backwards", "oldest value read as newest"),
    ("stale_recursive_state", "Loop reuses old inputs", "the first step, repeated"),
    ("omit_inverse_target_scaling", "Scaling never undone", "still in scaled units"),
    ("swap_recursive_targets", "Two series swapped", "each under the other's name"),
)
CONDITION, VISIBLE = "seasonal_scales", 26
SOURCES = ["experiments/protocol-v2.json", "experiments/results-v2/results.json"]


def build_bugs(root: Path):
    """One panel per bug: the same two series, the correct forecast and the forecast with the bug."""
    from timegym import Scenario

    root = Path(root)
    protocol, results = (_json(root / name) for name in SOURCES)
    condition = next(row for row in protocol["model_study"]["conditions"] if row["id"] == CONDITION)
    example = next(row for row in results["model"]["examples"] if row["condition"] == CONDITION)
    seed = min(row["seed"] for row in results["model"]["records"] if row["condition"] == CONDITION)
    saved = {row["branch"]: row["realized_mse"] for row in results["model"]["records"]
             if row["condition"] == CONDITION and row["seed"] == seed}
    # The frozen protocol calls the history length context_length.
    settings = {("history_length" if key == "context_length" else key): value
                for key, value in condition.items() if key != "id"}
    case = Scenario(**settings).generate(seed=seed)
    observed = case.observed.to_numpy(dtype=float)
    points = {branch: np.asarray(values, dtype=float) for branch, values in example["branch_points"].items()}
    for branch, forecast in points.items():
        np.testing.assert_allclose(np.mean((observed - forecast) ** 2), saved[branch], rtol=1e-9)

    horizon = condition["horizon"]
    history = case.task.history.to_numpy(dtype=float)[-VISIBLE:]
    everything = np.concatenate([history, *points.values()])
    pad = .05 * np.ptp(everything)
    limits = (everything.min() - pad, everything.max() + pad)
    canvas = Canvas(width=448, height=134)
    width, gap, top, height = 100, 16, 30, 82
    steps = np.arange(1, horizon + 1)
    for index, (bug, title, note) in enumerate(BUGS):
        x0 = index * (width + gap)
        canvas.text(x0, 7, title, size=8.2, weight="bold")
        canvas.text(x0, 19, note, size=6.2, color=MUTED)
        axes = Axes(canvas, (x0, top, width, height), (-VISIBLE + .5, horizon + .5), limits)
        canvas.line(axes.x(.5), top, axes.x(.5), top + height, color=AXIS, width=.7, dash=True)
        canvas.line(x0, top + height, x0 + width, top + height, color=AXIS, width=.7)
        for target in range(2):
            for step, value in zip(range(-VISIBLE + 1, 1), history[:, target]):
                canvas.circle(axes.x(step), axes.y(value), r=.95, color=GRAY)
        for target in range(2):
            canvas.polyline(axes.points(steps, points["clean"][:, target]), color=BLACK, width=1.2)
        for step, (first, second) in zip(steps, points[bug]):
            canvas.cross(axes.x(step), axes.y(first), r=1.35, color=BLUE, width=.75)
            canvas.marker(axes.x(step), axes.y(second), "square", r=1.05, color=ORANGE)
    legend(canvas, 0, 126, [("dots", GRAY, "history"), ("line", BLACK, "correct code"),
                            ("crosses", BLUE, "with the bug, first series"),
                            ("square", ORANGE, "with the bug, second series")], size=7)
    metadata = {
        "purpose": "The four bugs of Study 2 on the first test case of its seasonal condition; saved forecasts",
        "condition": CONDITION, "seed": seed, "history": history.tolist(),
        "forecasts": {branch: values.tolist() for branch, values in points.items()},
        "sources": _sources(root, SOURCES),
    }
    return canvas, metadata
