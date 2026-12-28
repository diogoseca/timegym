"""Detection curves of the two calibrated alarms on the Study 3 mutants (protocol 3.0, part 1)."""
from __future__ import annotations

from pathlib import Path

from vector_canvas import Canvas
from figure_common import BLUE, GRAY, MUTED, ORANGE
from figure_common import Axes, _digest, _json, _sources, legend

RESULTS = "experiments/results-v3/part-1/results.json"
MANIFEST = "experiments/results-v3/part-1/manifest.json"
# Levels k/240 drawn, k = 1, ..., LEVELS: up to a 10% false-alarm level.
LEVELS = 24
SOURCES = (("cosmic_ray", "Generated bugs"), ("catalogue", "Hand-placed bugs"), ("study2", "Study 2 bugs"))
ALARMS = (("answer_key", "answer-key alarm", BLUE, "circle", False), ("loss", "error alarm", ORANGE, "square", (3.2, 2.2)))


def build_curves(root: Path):
    """Detection and false-alarm curves of the answer-key and error alarms, Ridge pipeline of Study 3."""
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

    canvas = Canvas(width=448, height=164)
    left, top, width, height, gap = 26, 30, 84, 88, 16
    panels = [(kind, title, f"{evaluated[kind]} bugs, cases flagged", 1.0, "detection") for kind, title in SOURCES]
    panels.append(("clean", "No bug", "false alarms (other scale)", 0.15, "false_alarm"))
    plotted = {}
    for index, (kind, title, note, ceiling, field) in enumerate(panels):
        x0 = left + index * (width + gap) + (6 if index == 3 else 0)
        canvas.text(x0, 7, title, size=8.4, weight="bold")
        canvas.text(x0, 18.5, note, size=6.4, color=MUTED)
        axes = Axes(canvas, (x0, top, width, height), (0, .1), (0, ceiling))
        axes.ygrid((0, .5, 1) if ceiling == 1 else (0, .05, .1, .15), "{:.0%}".format, labels=index in (0, 3), size=6.4,
                   side="left" if index == 0 else "right")
        axes.xaxis((0, .05, .1), "{:.0%}".format, size=6.4)
        canvas.line(axes.x(.05), top, axes.x(.05), top + height, color=GRAY, width=.6, dash=(1.2, 1.6))
        if field == "false_alarm":
            canvas.line(axes.x(0), axes.y(0), axes.x(.1), axes.y(.1), color=GRAY, width=.6, dash=(1.2, 1.6))
        plotted[kind] = {}
        for alarm, _, color, shape, dash in ALARMS:
            source = curves[alarm][field] if field == "false_alarm" else curves[alarm][field][kind]
            values = source["pooled"][:LEVELS]
            points = axes.points(levels, values)
            canvas.polyline(points, color=color, width=1.35, dash=dash)
            for x, y in points[5::6]:
                canvas.marker(x, y, shape, r=2, color=color)
            plotted[kind][alarm] = values
    canvas.text(left + 2 * width + 1.5 * gap, top + height + 20, "level of the alarm: the false-alarm rate it aims at",
                size=7, color=MUTED, align="center")
    legend(canvas, 100, top + height + 37, [("line-circle", BLUE, "distance from the answer key"),
                                            ("dashed-square", ORANGE, "realized error")], size=7.2, gap=20)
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
