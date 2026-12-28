"""Scores of nine models on the default scorecard, beside the score a fitted true model gets."""
from __future__ import annotations

import csv
from pathlib import Path

from vector_canvas import Canvas
from figure_common import AXIS, INK, MUTED
from figure_common import _sources, shade

FOLDER = "experiments/results-v3/zoo"
MODELS = (("last_value", "Last\nvalue"), ("seasonal_naive", "Seasonal\nnaive"), ("ets", "ETS"),
          ("auto_arima", "Auto-\nARIMA"), ("theta", "Theta"), ("hgb_lags", "Boosting\non lags"),
          ("mlp_lags", "Perceptr.\non lags"), ("context_parroting", "Context\nparroting"),
          ("chronos_small", "Chronos"))
ROWS = (("noise", "Pure noise"), ("level", "Fixed level"), ("trend", "Trend"), ("seasonal", "Seasonal cycle"),
        ("trend_seasonal", "Trend + seasonal"), ("level_shift", "Sudden level shift"),
        ("mean_reverting", "Mean reversion"), ("cycles", "Irregular cycles"), ("random_walk", "Random walk"),
        ("random_walk_drift", "Random walk + drift"))


def build_models(root: Path):
    """One printed score per model, kind of series and noise level; darker is closer to the attainable score."""
    root = Path(root)
    tables, best = {}, {}
    for model, _ in MODELS:
        with (root / FOLDER / f"{model}.table.csv").open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key = row["pattern"], float(row["noise_sd"])
                if int(row["failed_checks"]):
                    raise ValueError(f"{model} failed a check on {key}")
                tables[model, key] = float(row["score"])
                if best.setdefault(key, float(row["attainable"])) != float(row["attainable"]):
                    raise ValueError("The models were scored against different attainable scores")
    canvas = Canvas(width=448, height=262)
    x0, cell_w, cell_h, first = 142, 34, 11, 26
    for index, (_, label) in enumerate(MODELS):
        canvas.text(x0 + (index + .5) * cell_w, 11, label, size=6.5, weight="bold", align="center")
    canvas.text(x0 - 17, 11, "Attain-\nable", size=6.5, weight="bold", align="center")
    y = first
    for pattern, label in ROWS:
        canvas.text(0, y + cell_h, label, size=7.3, weight="bold")
        for noise, words in ((.5, "low"), (2.0, "high")):
            canvas.text(x0 - 31, y + cell_h / 2, words, size=6.5, color=MUTED, align="right")
            canvas.text(x0 - 17, y + cell_h / 2, f"{best[pattern, noise]:.0f}", size=7.2, align="center")
            for index, (model, _) in enumerate(MODELS):
                score = tables[model, (pattern, noise)]
                close = min(score / best[pattern, noise], 1)
                left = x0 + index * cell_w
                canvas.rect(left + .5, y + .5, cell_w - 1, cell_h - 1, fill=shade(close))
                canvas.text(left + cell_w / 2, y + cell_h / 2, f"{score:.0f}", size=7.2, align="center",
                            color="#ffffff" if close > .58 else INK, weight="bold" if close > .58 else "normal")
            y += cell_h
        y += 1.4
    canvas.line(0, first - 2.5, 448, first - 2.5, color=AXIS, width=.6)
    metadata = {
        "purpose": "Scores of nine models at two noise levels; no ranking is claimed",
        "protocol_version": "3.0", "instances_per_cell": 30,
        "shade": "score divided by the attainable score of the cell, capped at 1",
        "scores": {model: {f"{pattern}/{noise:g}": tables[model, (pattern, noise)] for pattern, _ in ROWS
                           for noise in (.5, 2.0)} for model, _ in MODELS},
        "attainable": {f"{pattern}/{noise:g}": value for (pattern, noise), value in best.items()},
        "sources": _sources(root, [f"{FOLDER}/{model}.table.csv" for model, _ in MODELS]),
    }
    return canvas, metadata
