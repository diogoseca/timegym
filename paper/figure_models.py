"""Ten models beside the right one: scores with their ranges, where the points are lost, and every score."""
from __future__ import annotations

import csv
from pathlib import Path

from vector_canvas import Canvas
from figure_common import AXIS, BLUE, INK, MUTED, ORANGE
from figure_common import Axes, _sources, legend, shade

FOLDER = "experiments/results-v3-followup/summary"
LOW, HIGH = .5, 2.0
MODELS = (("ridge_quick_start", "Ridge on lags", "Ridge\non lags"),
          ("trained_network", "Neural network", "Neural\nnetwork"),
          ("hgb_lags", "Boosting on lags", "Boosting\non lags"), ("auto_arima", "AutoARIMA", "Auto-\nARIMA"),
          ("ets", "ETS", "ETS"), ("theta", "Theta", "Theta"), ("chronos_small", "Chronos", "Chronos"),
          ("context_parroting", "Context parroting", "Context\nparrot."),
          ("seasonal_naive", "Seasonal naive", "Seasonal\nnaive"), ("last_value", "Last value", "Last\nvalue"))
ROWS = (("noise", "Pure noise"), ("level", "Fixed level"), ("trend", "Trend"), ("seasonal", "Seasonal cycle"),
        ("trend_seasonal", "Trend + seasonal"), ("level_shift", "Sudden level shift"),
        ("mean_reverting", "Mean reversion"), ("cycles", "Irregular cycles"), ("random_walk", "Random walk"),
        ("random_walk_drift", "Random walk + drift"))
COLUMNS, LEFT, PANEL_W, GAP, ROW_H, TOP = 5, 84, 61, 13, 9.6, 18
MARK_BAND = "#9db9dc"  # a light step of BLUE, dark enough to see where the band is a hairline


def _rows(root, name):
    with (root / FOLDER / name).open(encoding="utf-8") as handle:
        rows = {(row["model"], row["pattern"], float(row["noise_sd"])): row for row in csv.DictReader(handle)}
    missing = [key for key in ((model, pattern, noise) for model, *_ in MODELS for pattern, _ in ROWS
                               for noise in (LOW, HIGH)) if key not in rows]
    if missing:
        raise ValueError(f"{name} lacks {missing[0]}")
    return rows


def _panels(canvas, titles, labels, xlabel):
    """Two rows of five panels with one set of row labels, each on an axis from 0 to 100."""
    height, panels = len(labels) * ROW_H, []
    for index, title in enumerate(titles):
        row, column = divmod(index, COLUMNS)
        left, top = LEFT + column * (PANEL_W + GAP), TOP + row * (height + 34) + 15
        axes = Axes(canvas, (left, top, PANEL_W, height), (0, 100), (0, 1))
        canvas.text(left, top - 8, title, size=6.7, weight="bold")
        axes.xaxis((0, 50, 100), grid=True, size=6.2)
        centers = [top + (place + .5) * ROW_H for place in range(len(labels))]
        if column == 0:
            for y, label in zip(centers, labels):
                canvas.text(left - 5, y, label, size=6.9, align="right")
        panels.append((axes, centers))
    canvas.text(LEFT + (COLUMNS * (PANEL_W + GAP) - GAP) / 2, TOP + 2 * (height + 34) - 1, xlabel, size=7, color=MUTED,
                align="center")
    return panels


def build_ranges(root: Path):
    """One panel per kind of series: every model's score with its 95% range over the band of the right model."""
    root = Path(root)
    saved = _rows(root, "against-right-model.csv")
    canvas, plotted = Canvas(width=448, height=286), {}
    titles = [label.replace("Random walk +", "Walk +") for _, label in ROWS]
    panels = _panels(canvas, titles, [label for _, label, _ in MODELS], "score, of 100")
    for (pattern, _), (axes, centers) in zip(ROWS, panels):
        band = [float(saved[MODELS[0][0], pattern, LOW][f"right_model{end}"]) for end in ("_low", "_high")]
        _, top, _, height = axes.box
        canvas.rect(axes.x(band[0]), top, max(axes.x(band[1]) - axes.x(band[0]), .8), height, fill=MARK_BAND)
        plotted[pattern] = {"right_model": band}
        for (model, *_), y in zip(MODELS, centers):
            row = saved[model, pattern, LOW]
            score, below, above = (float(row[key]) for key in ("score", "score_low", "score_high"))
            worse = row["verdict"] == "worse"
            color = ORANGE if worse else BLUE
            canvas.line(axes.x(below), y, axes.x(above), y, color=color, width=1.1)
            canvas.marker(axes.x(score), y, "triangle" if worse else "circle", r=2.2, color=color)
            plotted[pattern][model] = {"score": [score, below, above], "verdict": row["verdict"]}
    legend(canvas, LEFT, 5, [("band", MARK_BAND, "range of the right model, fitted"),
                             ("circle", BLUE, "as good as the right model"), ("triangle", ORANGE, "worse")], gap=10)
    return canvas, {"purpose": "Scores of ten models at low noise with 95% intervals, beside the right model fitted "
                               "to the same series", "protocol_version": "3.1", "noise_sd": LOW, "plotted": plotted,
                    "sources": _sources(root, [f"{FOLDER}/against-right-model.csv"])}


def build_split(root: Path):
    """One panel per model: the points it loses on each kind of series, by cause."""
    root = Path(root)
    saved = _rows(root, "split.csv")
    canvas, plotted = Canvas(width=448, height=286), {}
    panels = _panels(canvas, [label for _, label, _ in MODELS], [label for _, label in ROWS], "points lost, of 100")
    for (model, *_), (axes, centers) in zip(MODELS, panels):
        for (pattern, _), y in zip(ROWS, centers):
            row = saved[model, pattern, LOW]
            lost, right = float(row["lost"]), float(saved["right_model", pattern, LOW]["lost"])
            wrong = min(float(row["wrong_model"]), lost)
            start, middle, end = axes.x(0), axes.x(wrong), axes.x(lost)
            canvas.rect(start, y - 3.3, middle - start, 6.6, fill=ORANGE)
            canvas.hatch(start, y - 3.3, middle - start, 6.6, gap=3.2, width=.7)
            if end - middle > .8:
                canvas.rect(middle + .6, y - 3.3, end - middle - .6, 6.6, fill=BLUE)
            canvas.line(axes.x(right), y - 4.3, axes.x(right), y + 4.3, color=INK, width=1.1)
            plotted.setdefault(model, {})[pattern] = {"lost": lost, "wrong_model": wrong, "right_model_loses": right}
    end = legend(canvas, LEFT, 5, [("hatched", ORANGE, "wrong model: a long history does not help"),
                                   ("band", BLUE, "estimation: it does")], gap=10)
    canvas.line(end + 13, 1, end + 13, 9, color=INK, width=1.1)
    canvas.text(end + 17, 5, "right model", size=7)
    return canvas, {"purpose": "Points lost by ten models at low noise, divided into the cost of the wrong model and "
                               "estimation error; where more history made a model worse, all of the loss is drawn as "
                               "the cost of the wrong model", "protocol_version": "3.1", "noise_sd": LOW,
                    "plotted": plotted, "sources": _sources(root, [f"{FOLDER}/split.csv"])}


def build_models(root: Path):
    """One printed score per model, kind of series and noise level; darker is closer to the right model."""
    root = Path(root)
    saved = _rows(root, "against-right-model.csv")
    canvas, scores = Canvas(width=448, height=274), {}
    x0, cell_w, cell_h, first = 146, 30.2, 11, 26
    canvas.text(x0 - 17, 11, "Right\nmodel", size=6.1, weight="bold", align="center")
    for index, (_, _, label) in enumerate(MODELS):
        canvas.text(x0 + (index + .5) * cell_w, 11, label, size=6.1, weight="bold", align="center")
    y = first
    for pattern, label in ROWS:
        canvas.text(0, y + cell_h, label, size=7.3, weight="bold")
        for noise, words in ((LOW, "low"), (HIGH, "high")):
            best = float(saved[MODELS[0][0], pattern, noise]["right_model"])
            canvas.text(x0 - 31, y + cell_h / 2, words, size=6.5, color=MUTED, align="right")
            canvas.text(x0 - 17, y + cell_h / 2, f"{best:.0f}", size=7.2, align="center")
            scores.setdefault("right_model", {})[f"{pattern}/{noise:g}"] = best
            for index, (model, *_) in enumerate(MODELS):
                row = saved[model, pattern, noise]
                score = float(row["score"])
                close, left = min(score / best, 1), x0 + index * cell_w
                color = "#ffffff" if close > .58 else INK
                canvas.rect(left + .5, y + .5, cell_w - 1, cell_h - 1, fill=shade(close))
                canvas.text(left + cell_w / 2, y + cell_h / 2, f"{score:.0f}", size=7.2, align="center", color=color,
                            weight="bold" if close > .58 else "normal")
                if row["verdict"] != "worse":
                    canvas.circle(left + cell_w - 5, y + cell_h / 2, r=1.3, color=color)
                scores.setdefault(model, {})[f"{pattern}/{noise:g}"] = score
            y += cell_h
        y += 1.4
    canvas.line(0, first - 2.5, 448, first - 2.5, color=AXIS, width=.6)
    canvas.circle(x0 + 6, y + 8, r=1.3, color=INK)
    canvas.text(x0 + 11, y + 8, "as good as the right model: its 95% range includes it", size=6.8, color=MUTED)
    return canvas, {"purpose": "Scores of ten models at two noise levels; no ranking is claimed",
                    "protocol_version": "3.1", "scores": scores,
                    "shade": "score divided by the score of the right model on the same series, capped at 1",
                    "sources": _sources(root, [f"{FOLDER}/against-right-model.csv"])}
