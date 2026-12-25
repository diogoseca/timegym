"""Detection curves of the two calibrated alarms on the Study 3 mutants (protocol 3.0, part 1)."""
from __future__ import annotations

from pathlib import Path

from vector_canvas import Canvas
from figure_common import INK, ORANGE, GRAY, MUTED, GRID, AXIS
from figure_common import _json, _digest, _sources

RESULTS = "experiments/results-v3/part-1/results.json"
MANIFEST = "experiments/results-v3/part-1/manifest.json"
# Levels k/240 drawn, k = 1, ..., LEVELS: up to a 10% false-alarm level.
LEVELS = 24
SOURCES = (("cosmic_ray", "Generated mutants"), ("catalogue", "Catalogue mutants"), ("study2", "Study 2 bugs"))
ALARMS = (("answer_key", "Answer key", ORANGE, False), ("loss", "Realized error", INK, True))


def build_curves(root: Path):
    """Detection and false-alarm curves of the answer-key and loss alarms, Ridge pipeline of Study 3."""
    root = Path(root)
    results, manifest = _json(root / RESULTS), _json(root / MANIFEST)
    if _digest(root / RESULTS) != manifest["results_sha256"]:
        raise ValueError("The Study 3 part 1 results do not match their manifest")
    if (results["protocol_version"], results["part"]) != ("3.0", "part-1"):
        raise ValueError("Not the part 1 record of protocol 3.0")
    curves = results["ridge"]["curves"]
    if curves["levels"] != 240:
        raise ValueError("The detection curves are not on the grid k/240")
    levels = [k / 240 for k in range(1, LEVELS + 1)]
    # Rebuild the 5% point of each detection curve from the per-mutant alarm counts at that level.
    evaluated = {}
    for kind, _ in SOURCES:
        rates = {alarm: [] for alarm, *_ in ALARMS}
        for source in results["ridge"]["sources"]:
            if not source.get("conditions") or kind not in {label["kind"] for label in source["labels"]}:
                continue
            for alarm in rates:
                rows = [row["statistical"][alarm] for row in source["conditions"].values()]
                cases = sum(row["cases"] for row in rows)
                if cases:
                    rates[alarm].append(sum(row["alarms"] for row in rows) / cases)
        for alarm, found in rates.items():
            if abs(sum(found) / len(found) - curves[alarm]["detection"][kind]["pooled"][11]) > 1e-12:
                raise ValueError(f"The {alarm} curve of {kind} does not match its per-mutant alarm counts")
        evaluated[kind] = len(rates["loss"])

    canvas = Canvas(width=448, height=206)
    canvas.text(12, 12, "At the same level, the answer-key alarm flags a larger share of the bugs' cases", size=9.5,
                weight="bold")
    canvas.text(12, 27, "Share of each mutant's evaluation cases flagged, averaged over the mutants of a source; "
                "right, false alarms.", size=7.3, color=MUTED)
    left, top, width, height, gap = 34, 66, 84, 100, 16
    panels = [(kind, title, f"{evaluated[kind]} {'bugs' if kind == 'study2' else 'mutants'}", 1.0, "detection")
              for kind, title in SOURCES]
    panels.append(("clean", "Bug-free pipeline", "558 clean cases", 0.15, "false_alarm"))
    plotted = {}
    for index, (kind, title, note, ceiling, field) in enumerate(panels):
        x0 = left + index * (width + gap)
        y0 = top
        x = lambda level: x0 + level / levels[-1] * width
        y = lambda value: y0 + height - value / ceiling * height
        canvas.text(x0, y0 - 22, title, size=7.6, weight="bold")
        canvas.text(x0, y0 - 11, note, size=6.6, color=MUTED)
        ticks = (0, .25, .5, .75, 1) if ceiling == 1 else (0, .05, .1, .15)
        for tick in ticks:
            canvas.line(x0, y(tick), x0 + width, y(tick), color=GRID, width=.45)
            if index in (0, 3):
                label = f"{tick:.0%}"
                canvas.text(x0 - 4 if index == 0 else x0 + width + 4, y(tick), label, size=6.4, color=MUTED,
                            align="right" if index == 0 else "left")
        canvas.line(x0, y0 + height, x0 + width, y0 + height, color=AXIS, width=.6)
        for tick in (0, .05, .1):
            canvas.line(x(tick), y0 + height, x(tick), y0 + height + 2.5, color=AXIS, width=.5)
            canvas.text(x(tick), y0 + height + 8, f"{tick:.0%}", size=6.4, color=MUTED, align="center")
        canvas.line(x(12 / 240), y0, x(12 / 240), y0 + height, color=GRAY, width=.5, dash=True)
        if field == "false_alarm":
            canvas.line(x(0), y(0), x(levels[-1]), y(levels[-1]), color=GRAY, width=.6, dash=True)
        plotted[kind] = {}
        for alarm, label, color, dashed in ALARMS:
            source = curves[alarm][field] if field == "false_alarm" else curves[alarm][field][kind]
            values = source["pooled"][:LEVELS]
            canvas.polyline([(x(level), y(value)) for level, value in zip(levels, values)], color=color,
                            width=1.25, dash=dashed)
            canvas.circle(x(12 / 240), y(values[11]), r=1.6, color=color)
            plotted[kind][alarm] = values
        if index == 0:
            for alarm, label, color, dashed in ALARMS:
                value = plotted[kind][alarm][11]
                canvas.text(x(12 / 240) + 4, y(value) + (-6 if alarm == "answer_key" else 7), label, size=6.6,
                            color=color, weight="bold")
    canvas.text(left + (4 * width + 3 * gap) / 2, top + height + 22,
                "Level of the alarm, k/240 (the vertical line marks 12/240, the 5% level)", size=7, align="center")

    metadata = {
        "purpose": "The comparison of the two calibrated alarms that protocol 3.0 registered: detection curves",
        "protocol_version": "3.0", "part": "part-1", "learner": "ridge",
        "levels": f"k/240 for k = 1 to {LEVELS}",
        "definition": "Per source, the alarm rate of each non-equivalent mutant among its evaluated cases, pooled "
                      "over the six conditions, averaged over the mutants (protocol part_1.curves); the bug-free "
                      "panel is the clean pipeline's alarm rate over its 558 evaluation cases",
        "plotted": plotted, "mutants_averaged": evaluated,
        "sources": _sources(root, [RESULTS, MANIFEST]),
    }
    return canvas, metadata
