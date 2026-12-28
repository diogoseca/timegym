"""Which check sees which hand-placed bug, and the repair that makes forecasts worse.

``build_matrix`` draws the share of cases each check flags, from the Study 1 and Study 2
records and the exploratory answer-key alarm. ``build_repair`` draws the one condition where
the corrected code forecasts worse than the buggy code. Both read frozen records only.
"""
from __future__ import annotations

from pathlib import Path

from timegym.statistics import paired_t_interval as _interval
from vector_canvas import Canvas
from figure_common import AXIS, BLUE, GRAY, INK, MUTED, ORANGE
from figure_common import Axes, _digest, _json, _sources, _verify_summary, legend, shade

STUDY_1 = "experiments/results/results.json"
STUDY_2 = "experiments/results-v2/results.json"
STUDY_2_MANIFEST = "experiments/results-v2/manifest.json"
STUDY_2_PROTOCOL = "experiments/protocol-v2.json"
FOLLOWUP = "experiments/results-v2-followup/results.json"
FOLLOWUP_MANIFEST = "experiments/results-v2-followup/manifest.json"
FOLLOWUP_PROTOCOL = "experiments/protocol-v2-followup.json"

CHECKS = (("output", "Output\nchecks"), ("scalar_shift", "Shift: all\nseries"),
          ("target_shift", "Shift: each\nseries"), ("second_implementation", "Second\nimplementation"),
          ("loss", "Error\nalarm"), ("answer_key", "Answer-key\nalarm"), ("joint_spread", "Joint\nspread"))
OUTPUT_BUGS = (("clean", "No bug"), ("index_shift", "Dates one step late"), ("target_swap", "Two series swapped"),
               ("horizon_truncation", "One step missing"), ("nonfinite_point", "A missing value"),
               ("quantile_crossing", "Quantiles out of order"), ("sample_axis_swap", "Sample axes swapped"),
               ("variance_shrink", "Spread too small"), ("dependence_shuffle", "Samples shuffled"))
CODE_BUGS = (("clean", "No bug"), ("reverse_prediction_lags", "Lags read backwards"),
             ("stale_recursive_state", "Loop reuses old inputs"),
             ("omit_inverse_target_scaling", "Scaling never undone"),
             ("swap_recursive_targets", "Two series swapped in the loop"))


def _study_2(root):
    """The Study 2 record and its exploratory follow-up, each checked against its manifest."""
    results, manifest, protocol = _json(root / STUDY_2), _json(root / STUDY_2_MANIFEST), _json(root / STUDY_2_PROTOCOL)
    if _digest(root / STUDY_2) != manifest["results_sha256"]:
        raise ValueError("Supplement results do not match the recorded manifest")
    if _digest(root / STUDY_2_PROTOCOL) != manifest["protocol_sha256"] or protocol != manifest["protocol"]:
        raise ValueError("Supplement protocol does not match the recorded manifest")
    if results["protocol_sha256"] != manifest["protocol_sha256"] or results["protocol_version"] != "2.0":
        raise ValueError("Supplement result/protocol identity mismatch")
    followup, followup_manifest = _json(root / FOLLOWUP), _json(root / FOLLOWUP_MANIFEST)
    if _digest(root / FOLLOWUP) != followup_manifest["results_sha256"]:
        raise ValueError("Follow-up results do not match their manifest")
    if (_digest(root / FOLLOWUP_PROTOCOL) != followup_manifest["protocol_sha256"]
            or followup["protocol_version"] != "2.1" or followup["status"] != "exploratory"):
        raise ValueError("Follow-up result/protocol identity mismatch")
    if followup_manifest["frozen_inputs_sha256"][STUDY_2] != manifest["results_sha256"]:
        raise ValueError("The follow-up was computed from different Study 2 records")
    return results, manifest, protocol, followup


def build_matrix(root: Path):
    """Share of cases flagged, one row per hand-placed bug and one column per check."""
    root = Path(root)
    results, manifest, protocol, followup = _study_2(root)
    pilot = _json(root / STUDY_1)
    if _digest(root / STUDY_1) != manifest["original_pilot_results_sha256"]:
        raise ValueError("Pilot results no longer match the supplement's recorded digest")

    blocks = [("The output is damaged", OUTPUT_BUGS, []), ("The code is wrong", CODE_BUGS, [])]
    for key, label in OUTPUT_BUGS:
        summary = pilot["fault_summary"][key]
        cells = {name: summary[source] and [summary[source]["count"], summary[source]["n"]]
                 for name, source in (("output", "contract"), ("loss", "mse"), ("joint_spread", "covariance"))}
        blocks[0][2].append({"bug": key, "label": label, "cells": cells})
    if [key for key, _ in CODE_BUGS] != ["clean", *protocol["model_study"]["faults"]]:
        raise ValueError("The Study 2 bugs changed")
    expected = len(protocol["model_study"]["conditions"]) * protocol["model_study"]["evaluation_cases"]
    for key, label in CODE_BUGS:
        records = [row for row in results["model"]["records"] if row["branch"] == key]
        cells = {name: [sum(row["alarms"][source] for row in records), len(records)]
                 for name, source in (("output", "contract"), ("scalar_shift", "scalar_shift"),
                                      ("target_shift", "target_shift"), ("second_implementation", "conformance"),
                                      ("loss", "loss"))}
        rows = [row for row in followup["answer_key_alarm"]["rows"] if row["branch"] == key]
        if sum(row["loss_alarms"] for row in rows) != cells["loss"][0]:
            raise ValueError("The follow-up loss alarms disagree with the frozen records")
        cells["answer_key"] = [sum(row["answer_key_alarms"] for row in rows), sum(row["n"] for row in rows)]
        if any(n != expected for _, n in cells.values()):
            raise ValueError("Counts do not cover the specified fixed condition corpus")
        blocks[1][2].append({"bug": key, "label": label, "cells": cells})

    canvas = Canvas(width=448, height=246)
    x0, cell_w, cell_h = 122, 46.5, 12.6
    for column, (_, header) in enumerate(CHECKS):
        canvas.text(x0 + (column + .5) * cell_w, 11, header, size=6.7, weight="bold", align="center")
    y = 27
    for title, _, rows in blocks:
        count = rows[0]["cells"]["output"][1]
        canvas.text(0, y + 5, title, size=8, weight="bold")
        canvas.text(x0, y + 5, f"share of {count} cases flagged", size=6.6, color=MUTED)
        y += 12.5
        for index, row in enumerate(rows):
            canvas.text(8, y + cell_h / 2, row["label"], size=7.2)
            for column, (key, _) in enumerate(CHECKS):
                left = x0 + column * cell_w
                found = row["cells"].get(key)
                if not found:
                    canvas.text(left + cell_w / 2, y + cell_h / 2, "–", size=7, color=GRAY, align="center")
                    continue
                share = found[0] / found[1]
                canvas.rect(left + .6, y + .6, cell_w - 1.2, cell_h - 1.2, fill=shade(share))
                canvas.text(left + cell_w / 2, y + cell_h / 2, f"{100 * share:.0f}%", size=7.2, align="center",
                            color="#ffffff" if share > .45 else INK, weight="bold" if share > .45 else "normal")
            y += cell_h
            if index == 0:
                canvas.line(0, y + .8, 448, y + .8, color=AXIS, width=.6)
                y += 1.6
        y += 8
    metadata = {
        "purpose": "Share of cases each check flags for every bug placed by hand",
        "protocol_versions": ["1.1", "2.0", "2.1"], "check_order": [key for key, _ in CHECKS],
        "not_run": "A dot marks a check that the study did not run, or could not run on that output",
        "exploratory_checks": {"answer_key": "Alarm on the distance from the answer key; exploratory follow-up "
                                             "(protocol 2.1) chosen after the protocol 2.0 results were known"},
        "plotted": {"study_1": blocks[0][2], "study_2": blocks[1][2]},
        "aggregation": "Descriptive counts over the fixed conditions; no pooled IID interval",
        "sources": _sources(root, [STUDY_1, STUDY_2_PROTOCOL, STUDY_2, STUDY_2_MANIFEST, FOLLOWUP_PROTOCOL, FOLLOWUP,
                                   FOLLOWUP_MANIFEST]),
    }
    return canvas, metadata


def build_repair(root: Path):
    """The random walk with drift on which fixing the stale recursive state makes forecasts worse."""
    root = Path(root)
    results, _, _, followup = _study_2(root)
    selected = next(row for row in results["model"]["loss_summaries"]
                    if row["condition"] == "random_walk_drifts" and row["fault"] == "stale_recursive_state")
    records = {branch: {row["seed"]: row for row in results["model"]["records"]
                        if row["condition"] == selected["condition"] and row["branch"] == branch}
               for branch in (selected["fault"], "clean")}
    clean, faulty = records["clean"], records[selected["fault"]]
    if set(clean) != set(faulty):
        raise ValueError("Repair comparison has unpaired cases")
    seeds = sorted(clean)
    summary = _interval([clean[seed]["realized_mse"] - faulty[seed]["realized_mse"] for seed in seeds])
    _verify_summary(summary, selected["clean_minus_faulty_mse"])
    pairs = [(faulty[seed]["mean_reference_mse"], clean[seed]["mean_reference_mse"]) for seed in seeds]
    mechanism = followup["repair_mechanism"]
    _verify_summary(_interval([b - a for a, b in pairs]), mechanism["frozen_clean_minus_faulty_reference_mse"])
    closer = sum(a < b for a, b in pairs)
    if closer != mechanism["faulty_closer_to_answer_key"]:
        raise ValueError("The follow-up counts a different number of closer cases")

    canvas = Canvas(width=448, height=176)
    top, height = 34, 104
    canvas.text(0, 7, "Error grows only when the loop works", size=8.4, weight="bold")
    canvas.text(0, 19, "avoidable error at each step ahead, mean of 64 cases", size=6.6, color=MUTED)
    axes = Axes(canvas, (22, top, 178, height), (.7, 8.3), (0, 1.04))
    axes.ygrid((0, .25, .5, .75, 1))
    axes.xaxis(range(1, 9), label="steps ahead")
    steps = mechanism["per_step_squared_distance"]
    for key, color, shape, dash in (("clean", BLUE, "circle", False),
                                    ("stale_recursive_state", ORANGE, "square", (3.2, 2.2))):
        points = axes.points(range(1, 9), steps[key])
        canvas.polyline(points, color=color, width=1.4, dash=dash)
        for x, y in points:
            canvas.marker(x, y, shape, r=2.4, color=color)
    canvas.text(axes.x(6.2), axes.y(.93), "correct code", size=7.4, weight="bold", align="right")
    canvas.text(axes.x(8.2), axes.y(.27), "with the bug", size=7.4, weight="bold", align="right")

    canvas.text(244, 7, f"The buggy code is closer in {closer} of {len(pairs)} cases", size=8.4, weight="bold")
    canvas.text(244, 19, "avoidable error of each case, log scale", size=6.6, color=MUTED)
    low, high = .01, 10
    if min(min(p) for p in pairs) < low or max(max(p) for p in pairs) > high:
        raise ValueError("A case falls outside the axes")
    axes = Axes(canvas, (272, top, 168, height), (low, high), (low, high), xlog=True, ylog=True)
    ticks = (.01, .1, 1, 10)
    axes.ygrid(ticks)
    axes.xaxis(ticks, label="with the bug", grid=True)
    canvas.line(axes.x(low), axes.y(low), axes.x(high), axes.y(high), color=GRAY, width=.8, dash=True)
    for a, b in pairs:
        if a < b:
            canvas.marker(axes.x(a), axes.y(b), "square", r=2, color=ORANGE, width=.5)
        else:
            canvas.marker(axes.x(a), axes.y(b), "circle", r=2.1, color=BLUE, open=True, width=1)
    canvas.text(244, top + height / 2, "correct\ncode", size=7, color=MUTED, align="center")
    legend(canvas, 262, 171, [("square", ORANGE, "buggy code closer"), ("open-circle", BLUE, "correct code closer")],
           size=7, gap=10)
    metadata = {
        "purpose": "A correctness-versus-accuracy counterexample: the correct code is the less accurate one",
        "protocol_versions": ["2.0", "2.1"], "condition": selected["condition"], "fault": selected["fault"],
        "selection": "Descriptive counterexample among 24 exploratory fault-condition comparisons",
        "clean_minus_faulty_realized_mse": summary, "cases_improved": selected["cases_improved_by_repair"],
        "faulty_closer_to_answer_key": closer, "per_step_squared_distance": steps,
        "plotted_pairs": [list(pair) for pair in pairs],
        "sources": _sources(root, [STUDY_2_PROTOCOL, STUDY_2, STUDY_2_MANIFEST, FOLLOWUP_PROTOCOL, FOLLOWUP,
                                   FOLLOWUP_MANIFEST]),
    }
    return canvas, metadata
