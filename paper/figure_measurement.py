"""Checking the checks: false alarms over suites, the margin decision, and an entropy bound.

Both figures read the frozen Study 3 records (protocol 3.0, parts 3, 4 and 5).
"""
from __future__ import annotations

import csv
from pathlib import Path

from vector_canvas import Canvas
from figure_common import AXIS, BLUE, GREEN, GRID, INK, MUTED, ORANGE
from figure_common import Axes, _digest, _json, _sources, legend

RECORDS = "experiments/results-v3"
METHODS = (("raw", "each test at 5%", ORANGE, "square"), ("holm", "Holm", GREEN, "triangle"),
           ("fisher", "Fisher", BLUE, "circle"))
VARIANTS = (("clean", "No bug"), ("partial_shuffle", "Samples partly shuffled"), ("reduced_spread", "Spread too small"))


def _rows(root, part, name):
    folder = root / RECORDS / part
    if _digest(folder / "results.json") != _json(folder / "manifest.json")["results_sha256"]:
        raise ValueError(f"The Study 3 {part} results do not match their manifest")
    with (folder / name).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def build_measurement(root: Path):
    """Left: suites flagged by three rules. Right: how often the margin verdicts err at the margin."""
    root = Path(root)
    suites = {(row["variant"], row["method"]): row for row in _rows(root, "part-3", "variants.csv")}
    cells = [row for row in _rows(root, "part-4", "cells.csv") if float(row["multiple"]) == 1]
    if len(cells) != 32:
        raise ValueError("The margin study has 32 cells on the margin")
    canvas = Canvas(width=448, height=158)
    count = int(suites["clean", "raw"]["n"])
    canvas.text(0, 7, "Four tests, one verdict", size=8.4, weight="bold")
    canvas.text(0, 19, f"share of {count} suites flagged, 95% interval", size=6.6, color=MUTED)
    axes = Axes(canvas, (92, 30, 122, 96), (0, 1), (0, 1))
    axes.xaxis((0, .05, .25, .5, .75, 1), lambda v: "" if v == .05 else f"{v:.0%}", grid=True, size=6.6)
    canvas.line(axes.x(.05), 30, axes.x(.05), 126, color=MUTED, width=.7, dash=(1.2, 1.6))
    plotted = {}
    for index, (variant, label) in enumerate(VARIANTS):
        base = 30 + 96 * (index + .5) / 3
        canvas.text(88, base, label.replace(" partly", "\npartly").replace(" too", "\ntoo"), size=7.2, align="right")
        if index:
            canvas.line(92, base - 16, 214, base - 16, color=GRID, width=.5)
        for step, (method, _, color, shape) in enumerate(METHODS):
            row, y = suites[variant, method], base + (step - 1) * 9
            low, high = float(row["lower95"]), float(row["upper95"])
            share = int(row["suites_flagged"]) / int(row["n"])
            canvas.line(axes.x(low), y, axes.x(high), y, color=color, width=1.1)
            canvas.marker(axes.x(share), y, shape, r=2.4, color=color)
            plotted[f"{variant}/{method}"] = {"flagged": int(row["suites_flagged"]), "n": int(row["n"]),
                                              "ci95": [low, high]}
    legend(canvas, 6, 150, [(shape, color, label) for _, label, color, shape in METHODS], size=6.8, gap=6)

    left = 252
    canvas.text(left, 7, "A verdict that errs more than designed", size=8.4, weight="bold")
    canvas.text(left, 19, "share of 381 repetitions, truth exactly on the margin", size=6.6, color=MUTED)
    axes = Axes(canvas, (left + 24, 30, 170, 96), (0, 2), (0, .32))
    axes.ygrid((0, .1, .2, .3), "{:.0%}".format)
    canvas.line(axes.x(0), axes.y(.05), axes.x(2), axes.y(.05), color=INK, width=.9, dash=(1.2, 1.6))
    canvas.text(axes.x(0) - 4, axes.y(.05), "design", size=6.6, weight="bold", align="right")
    canvas.line(axes.x(0), 126, axes.x(2), 126, color=AXIS, width=.7)
    shares = {}
    ordered = sorted(cells, key=lambda row: (row["direction"], row["condition"], float(row["margin"]), int(row["n_paths"])))
    for column, (verdict, label) in enumerate((("FAIL", "FAIL"), ("WITHIN_TOLERANCE", "WITHIN TOLERANCE"))):
        canvas.text(axes.x(column + .5), 134, label, size=7, weight="bold", align="center")
        for direction, color, shape, start in (("shrink", BLUE, "circle", .1), ("inflate", ORANGE, "square", .55)):
            group = [row for row in ordered if row["direction"] == direction]
            for index, row in enumerate(group):
                share = int(row[f"{verdict}_count"]) / int(row["repetitions"])
                canvas.marker(axes.x(column + start + .35 * index / (len(group) - 1)), axes.y(share), shape, r=1.9,
                              color=color, open=direction == "inflate", width=.9)
                shares.setdefault(verdict, {}).setdefault(direction, []).append(share)
    legend(canvas, left + 10, 150, [("circle", BLUE, "spread too narrow"), ("open-square", ORANGE, "spread too wide")],
           size=6.8, gap=8)
    metadata = {
        "purpose": "Family-wise false alarms with and without correction, and the error rates of the margin verdicts",
        "protocol_version": "3.0", "parts": ["part-3", "part-4"], "suites": plotted, "margin_shares": shares,
        "order": "within a direction, cells are ordered by condition, margin and number of paths",
        "sources": _sources(root, [f"{RECORDS}/{part}/{name}" for part, table in
                                   (("part-3", "variants.csv"), ("part-4", "cells.csv"))
                                   for name in ("results.json", "manifest.json", table)]),
    }
    return canvas, metadata


ROWS = (("noise", "Pure noise"), ("level", "Fixed level"), ("mean_reverting", "Mean reversion"),
        ("cycles", "Irregular cycles"), ("seasonal", "Seasonal cycle"), ("level_shift", "Level shift"),
        ("trend", "Trend"), ("trend_seasonal", "Trend + seasonal"), ("random_walk", "Random walk*"),
        ("random_walk_drift", "Random walk, drift*"))


def build_bound(root: Path):
    """The spectral bound divided by the exact unavoidable error, for the 20 scorecard cells."""
    root = Path(root)
    rows = {(row["pattern"], float(row["noise_sd"])): row for row in _rows(root, "part-5", "table.csv")}
    if {pattern for pattern, _ in rows} != {key for key, _ in ROWS}:
        raise ValueError("The predictability table covers other rows")
    canvas = Canvas(width=448, height=158)
    top, row_h = 14, 11.6
    limits = (.11, 45)
    axes = Axes(canvas, (100, top, 340, len(ROWS) * row_h), limits, (0, 1), xlog=True)
    axes.xaxis((.2, .5, 1, 2, 5, 10, 20), lambda v: f"{v:g}×", grid=True)
    canvas.line(axes.x(1), top - 2, axes.x(1), top + len(ROWS) * row_h, color=INK, width=1)
    canvas.text(axes.x(1), 6, "exact", size=7.2, weight="bold", align="center")
    canvas.text(axes.x(1) - 22, 6, "too low", size=6.8, color=MUTED, align="right")
    canvas.text(axes.x(1) + 22, 6, "too high", size=6.8, color=MUTED)
    plotted = {}
    for index, (key, label) in enumerate(ROWS):
        y = top + (index + .5) * row_h
        canvas.text(95, y, label, size=7.2, align="right")
        for noise, offset, color, shape in ((.5, -2.5, BLUE, "circle"), (2.0, 2.5, ORANGE, "diamond")):
            row = rows[key, noise]
            low, middle, high = (float(row[f"primary_{name}"]) for name in ("p05", "median", "p95"))
            if low < limits[0] or high > limits[1]:
                raise ValueError(f"The {key} interval falls outside the axis")
            canvas.line(axes.x(low), y + offset, axes.x(high), y + offset, color=color, width=1)
            canvas.marker(axes.x(middle), y + offset, shape, r=1.9, color=color, open=noise == 2.0)
            plotted[f"{key}/{noise:g}"] = [low, middle, high]
    legend(canvas, 100, 152, [("circle", BLUE, "low noise"), ("open-diamond", ORANGE, "high noise")], size=7)
    canvas.text(440, 152, "median and 5th to 95th percentile, 200 series", size=6.8, color=MUTED, align="right")
    metadata = {
        "purpose": "A predictability bound measured against the exact value it estimates",
        "protocol_version": "3.0", "part": "part-5", "ratio_p05_median_p95": plotted,
        "undefined_rows": "the two random walks have no stationary spectrum, so the bound is not defined for them",
        "sources": _sources(root, [f"{RECORDS}/part-5/{name}" for name in ("results.json", "manifest.json", "table.csv")]),
    }
    return canvas, metadata
