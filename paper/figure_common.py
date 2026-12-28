"""Palette, axes, legends and record helpers shared by the manuscript figures.

BLUE, ORANGE and GREEN stay apart for readers with protanopia, deuteranopia and
tritanopia (smallest pairwise OKLab distance 10 of 100 under simulation), and no figure
relies on them alone: every series also has its own marker shape, line style, texture
or printed label.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path

import numpy as np

INK = "#18314b"
MUTED = "#5b646c"
GRID = "#e4e7ea"
AXIS = "#b9bfc5"
GRAY = "#808080"
BLACK = "#000000"
BLUE = "#1f66c1"
ORANGE = "#d4580f"
GREEN = "#009e73"
BAND = "#dbe6f4"         # prediction band, the lightest step of BLUE
UNAVOIDABLE = "#c3c9cf"  # noise nobody could predict: plain gray
AVOIDABLE = "#e8915b"    # what the forecaster missed: orange, always hatched


def notebook_literal(path: Path, cell_id: str, name: str, *, expect_len: int | None = None):
    """Read one literal assignment without executing notebook code."""
    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cells = [cell for cell in notebook["cells"] if cell.get("id") == cell_id]
        if len(cells) != 1 or cells[0]["cell_type"] != "code":
            raise ValueError(f"Expected one {cell_id} code cell in {path}")
        tree = ast.parse("".join(cells[0]["source"]))
        assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)]
        if len(assignments) != 1:
            raise ValueError(f"Expected one literal {name} assignment in {path}:{cell_id}")
        value = ast.literal_eval(assignments[0].value)
    except (KeyError, TypeError, SyntaxError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid notebook specification {path}:{cell_id}:{name}") from exc
    except ValueError as exc:
        raise ValueError(f"Invalid literal {path}:{cell_id}:{name}: {exc}") from exc
    if expect_len is not None and (not isinstance(value, (list, tuple, dict)) or len(value) != expect_len):
        raise ValueError(f"Expected {expect_len} entries in {path}:{cell_id}:{name}")
    return value


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sources(root, names):
    return {name: _digest(root / name) for name in names}


def _verify_summary(actual, saved):
    if actual["n"] != saved["n"]:
        raise ValueError("Saved summary has a different case count")
    np.testing.assert_allclose([actual["mean"], *actual["ci95"]],
                               [saved["mean"], *saved["ci95"]], rtol=1e-12, atol=1e-30)


class Axes:
    """A plotting box on a canvas: maps data to bp and draws grid lines, ticks and labels."""

    def __init__(self, canvas, box, xlim, ylim, *, xlog=False, ylog=False):
        self.canvas, self.box = canvas, tuple(float(value) for value in box)
        self.xlim, self.ylim, self.xlog, self.ylog = xlim, ylim, xlog, ylog

    @staticmethod
    def _share(value, limits, log):
        low, high = limits
        if log:
            value, low, high = math.log(value), math.log(low), math.log(high)
        return (float(value) - low) / (high - low)

    def x(self, value):
        left, _, width, _ = self.box
        return left + self._share(value, self.xlim, self.xlog) * width

    def y(self, value):
        _, top, _, height = self.box
        return top + (1 - self._share(value, self.ylim, self.ylog)) * height

    def points(self, xs, ys):
        return [(self.x(a), self.y(b)) for a, b in zip(xs, ys)]

    def ygrid(self, ticks, fmt="{:g}".format, *, labels=True, size=6.8, side="left"):
        left, _, width, _ = self.box
        for tick in ticks:
            self.canvas.line(left, self.y(tick), left + width, self.y(tick), color=GRID, width=.5)
            if labels:
                self.canvas.text(left - 4 if side == "left" else left + width + 4, self.y(tick), fmt(tick), size=size,
                                 color=MUTED, align="right" if side == "left" else "left")

    def xaxis(self, ticks, fmt="{:g}".format, *, label=None, size=6.8, grid=False):
        left, top, width, height = self.box
        bottom = top + height
        for tick in ticks:
            if grid:
                self.canvas.line(self.x(tick), top, self.x(tick), bottom, color=GRID, width=.5)
            self.canvas.line(self.x(tick), bottom, self.x(tick), bottom + 2.5, color=AXIS, width=.6)
            self.canvas.text(self.x(tick), bottom + 8, fmt(tick), size=size, color=MUTED, align="center")
        self.canvas.line(left, bottom, left + width, bottom, color=AXIS, width=.7)
        if label:
            self.canvas.text(left + width / 2, bottom + 18.5, label, size=7, color=MUTED, align="center")


def shade(fraction):
    """A cell of a heat map: one hue, light to dark. The cell always prints its number as well."""
    low, high = np.array([238, 243, 249]), np.array([20, 74, 145])
    return "#" + "".join(f"{channel:02x}" for channel in np.rint(low + fraction * (high - low)).astype(int))


def text_width(text, size, weight="normal"):
    """Width in bp of one line in DejaVu Sans, the wider of the two typefaces the figures are set in."""
    from matplotlib.backends.backend_agg import RendererAgg
    from matplotlib.font_manager import FontProperties
    if not hasattr(text_width, "renderer"):
        text_width.renderer = RendererAgg(10, 10, 72)
    prop = FontProperties(family="DejaVu Sans", size=size, weight=weight)
    return text_width.renderer.get_text_width_height_descent(text, prop, ismath=False)[0]


def legend(canvas, x, y, entries, size=7, gap=14):
    """One row of keys. Each entry is (kind, color, label); kind names the mark the plot uses."""
    for kind, color, label in entries:
        if kind == "dots":
            for step in (1.5, 6, 10.5):
                canvas.circle(x + step, y, r=.9, color=color)
        elif kind == "crosses":
            for step in (2, 7, 12):
                canvas.cross(x + step, y, r=1.5, color=color, width=.7)
        elif kind == "line":
            canvas.line(x, y, x + 14, y, color=color, width=1.3)
        elif kind == "dashed":
            canvas.line(x, y, x + 14, y, color=color, width=1.3, dash=(3.2, 2.2))
        elif kind == "band":
            canvas.rect(x, y - 3.2, 14, 6.4, fill=color)
        elif kind == "hatched":
            canvas.rect(x, y - 3.2, 14, 6.4, fill=color)
            canvas.hatch(x, y - 3.2, 14, 6.4, gap=3.2, width=.7)
        elif kind.startswith("line-") or kind.startswith("dashed-"):
            style, shape = kind.split("-")
            canvas.line(x, y, x + 14, y, color=color, width=1.3, dash=(3.2, 2.2) if style == "dashed" else False)
            canvas.marker(x + 7, y, shape, r=2.1, color=color)
        elif kind.startswith("open-"):
            canvas.marker(x + 10, y, kind.split("-")[1], r=2.3, color=color, open=True)
        else:
            canvas.marker(x + 10, y, kind, r=2.3, color=color)
        canvas.text(x + 18, y, label, size=size, color=INK)
        x += 18 + text_width(label, size) + gap
    return x - gap
