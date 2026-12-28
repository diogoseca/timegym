"""Read and check the Study 3 records (protocol 3.0) for the paper.

    python -m experiments.render_study3

Writes paper/generated-study3.tex, the Study 3 part of the Results section. Nothing is run again: every record
under experiments/results-v3 is checked against its manifest, the registered protocol and the frozen files, every
statement the manuscript makes from the records is checked, and the numbers that the hand-written prose quotes
become LaTeX macros, which experiments.render_supplement appends to paper/generated-macros.tex.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import stdev

from scipy.stats import binomtest

from timegym.statistics import wilson_interval

from .common import require_conclusion, sha256

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/results-v3"
PROTOCOL = ROOT / "experiments/protocol-v3.json"
PARTS = ("part-1", "part-2", "part-3", "part-4", "part-5")
KINDS = ("cosmic_ray", "catalogue", "study2")
LEARNERS = ("hgb", "mlp_window_standardized", "mlp_raw")
SCALING_FUNCTIONS = ("fit_scaler", "apply_scaler", "invert_scaler")
SHARED = {"catalogue", "study2"}
CHECK_LABELS = {
    "output": "Output checks", "scalar_shift": "Shift all series", "target_shift": "Shift each series",
    "calibrated_shift": "Calibrated shift check", "second_implementation": "Second implementation",
    "loss": "Error alarm", "answer_key": "Answer-key alarm", "paired": "Paired check",
}
PART_1_CHECKS = ("output", "scalar_shift", "target_shift", "loss", "answer_key", "paired", "second_implementation")
PART_2_CHECKS = ("output", "scalar_shift", "target_shift", "calibrated_shift", "loss", "answer_key", "paired")
LEARNER_LABELS = {"ridge": "Ridge", "hgb": "Histogram gradient boosting",
                  "mlp_window_standardized": "Perceptron, scaled lags",
                  "mlp_raw": "Perceptron, raw lags"}
LEARNER_HEADS = {"hgb": "Boosting", "mlp_window_standardized": "Perceptron, scaled lags",
                 "mlp_raw": "Perceptron, raw lags"}
CLASS_LABELS = {"exact": "Exact", "in distribution": "In distribution", "not applicable": "Not applicable"}
SUITE_CONDITIONS = {"factorized_white_noise": "White noise: independent targets",
                    "correlated_white_noise": "White noise: correlated targets",
                    "negative_ar1": "Negative AR(1)",
                    "correlated_random_walk": "Correlated random walk with drift"}
VARIANT_LABELS = {"clean": "Correct samples", "partial_shuffle": "Half of the samples shuffled",
                  "reduced_spread": "Spread too small"}
PATTERN_LABELS = {"noise": "Pure noise", "level": "Noise around a fixed level", "trend": "Straight-line trend",
                  "seasonal": "Repeating seasonal cycle", "trend_seasonal": "Trend plus seasonal cycle",
                  "level_shift": "Sudden level shift", "mean_reverting": "Mean reversion (AR(1))",
                  "cycles": "Irregular cycles (AR(2))", "random_walk": "Random walk",
                  "random_walk_drift": "Random walk with drift"}
STATIONARY = ("noise", "level", "mean_reverting", "cycles")
PRETRAINED = "chronos_small"
# The protocol's part_6_zoo.declared_overlap, written before the run: how each kind of series relates to the
# synthetic data the pretrained model was trained on.
PRETRAINING_OVERLAP = {"resembling": ("noise", "level", "trend", "seasonal", "trend_seasonal"),
                       "partly": ("cycles",),
                       "not_contained": ("level_shift", "mean_reverting", "random_walk", "random_walk_drift")}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def table(path):
    with Path(path).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def rate(count, n):
    """Count, size and Wilson 95% interval, as the records store a rate."""
    return wilson_interval([True] * count + [False] * (n - count))


def digest_at_the_runs(protocol):
    """The digest of the protocol as Parts 1 to 5 and the eight local models read it.

    Those runs came before the commit that wrote the Chronos revision, the one value the protocol still allowed
    to change; with that value set back to null, the file is the one they hashed.
    """
    earlier = json.loads(json.dumps(protocol))
    for model in earlier["part_6_zoo"]["models"]:
        if model["id"] == PRETRAINED:
            model["revision"] = None
    return hashlib.sha256((json.dumps(earlier, indent=2) + "\n").encode("utf-8")).hexdigest()


def validate_part(part, results, manifest, protocol, folder, root=ROOT):
    """Raise unless a part's record, its manifest, the protocol and the frozen inputs agree."""
    if sha256(folder / "results.json") != manifest["results_sha256"]:
        raise ValueError(f"{part}: the results do not match their manifest fingerprint")
    if manifest["protocol_sha256"] != digest_at_the_runs(protocol):
        raise ValueError(f"{part}: the record was not made from the registered protocol")
    if (results["protocol_version"], results["part"], results["study_id"]) != ("3.0", part, protocol["study_id"]):
        raise ValueError(f"{part}: not a record of this part of protocol 3.0")
    for item in protocol["frozen_inputs"].values():
        if manifest["frozen_inputs_sha256"][item["path"]] != item["sha256"]:
            raise ValueError(f"{part}: frozen input {item['path']} differs from the registered one")
    if part in ("part-1", "part-2"):
        registered = protocol["part_1_generated_mutants"]
        if not (results["mutant_manifest_sha256"] == manifest["mutant_manifest_sha256"]
                == registered["sources"]["manifest"]["sha256"]):
            raise ValueError(f"{part}: the mutants are not the committed set")
        for name, digest in registered["subject"]["frozen_files_sha256"].items():
            if manifest["source_files"][name] != digest or sha256(root / name) != digest:
                raise ValueError(f"{part}: frozen file {name} changed")


def validate_model(model, manifest, protocol, folder, protocol_path=PROTOCOL):
    """Raise unless a scorecard's files match its manifest and the protocol it was made from."""
    if manifest["model_id"] != model:
        raise ValueError(f"{model}: the manifest names another model")
    if manifest["baseline_sha256"] != sha256(folder / f"{model}.json"):
        raise ValueError(f"{model}: the saved scorecard does not match its manifest")
    if manifest["table_sha256"] != sha256(folder / f"{model}.table.csv"):
        raise ValueError(f"{model}: the scorecard table does not match its manifest")
    registered = protocol["part_6_zoo"]
    if manifest["scorecard"] != {"seed": 14_000_000, "instances": 30, "other_arguments": "defaults"}:
        raise ValueError(f"{model}: not the registered scorecard")
    if model == PRETRAINED:
        entry = next(row for row in registered["models"] if row["id"] == model)
        pretrained = manifest["pretrained_environment"]
        if manifest["protocol_sha256"] != sha256(protocol_path) or pretrained["resolved_commit"] != entry["revision"]:
            raise ValueError(f"{model}: the scorecard was not made from the registered model revision")
    elif manifest["protocol_sha256"] != digest_at_the_runs(protocol):
        raise ValueError(f"{model}: the record was not made from the registered protocol")


def load_study3(directory=RESULTS, root=ROOT):
    """Every Study 3 record, validated: parts, mutant manifest, warning tables and the scorecards."""
    directory = Path(directory)
    protocol_path = root / "experiments/protocol-v3.json"
    protocol = load(protocol_path)
    if protocol["protocol_version"] != "3.0" or protocol["status"] != "registered":
        raise ValueError("Expected the registered protocol 3.0")
    records = {"protocol": protocol, "parts": {}, "manifests": {}, "zoo": {}, "zoo_manifests": {}}
    for part in PARTS:
        results, manifest = load(directory / part / "results.json"), load(directory / part / "manifest.json")
        validate_part(part, results, manifest, protocol, directory / part, root=root)
        records["parts"][part], records["manifests"][part] = results, manifest
    mutants = directory / "mutants/manifest.json"
    if sha256(mutants) != protocol["part_1_generated_mutants"]["sources"]["manifest"]["sha256"]:
        raise ValueError("The mutant manifest is not the registered one")
    records["mutants"] = load(mutants)
    # The warning tables were tallied after the run from unit records that are not kept; no manifest lists them.
    records["warnings"] = {part: table(directory / part / "warnings.csv") for part in ("part-1", "part-2")}
    for row in protocol["part_6_zoo"]["models"]:
        model = row["id"]
        manifest = load(directory / "zoo" / f"{model}.manifest.json")
        validate_model(model, manifest, protocol, directory / "zoo", protocol_path)
        records["zoo"][model] = table(directory / "zoo" / f"{model}.table.csv")
        records["zoo_manifests"][model] = manifest
    records["subject_lines"] = len((root / "experiments/study3_subject.py").read_text().splitlines())
    return records


def caught_flags(source, check, kind):
    """Per condition, whether ``check`` caught ``source`` as a member of the Holm family of ``kind``."""
    flags = []
    for row in source["conditions"].values():
        decision = row["decisions"][check]
        flags.append(bool(decision["caught"]) if "caught" in decision else bool(decision[kind]["holm"]))
    return flags


def kinds_of(source):
    return {label["kind"] for label in source["labels"]}


def caught_summary(learner, checks):
    """Per kind and check: mutants caught in at least one condition, in every condition, and pairs caught."""
    out = {}
    for kind in KINDS:
        members = [source for source in learner["sources"] if source.get("conditions") and kind in kinds_of(source)]
        stages = learner["funnel"][kind]["stages"]
        out[kind] = {"mutants": len(members), "pairs": sum(len(source["conditions"]) for source in members),
                     "generated": stages["generated"], "runnable": stages["runnable"],
                     "equivalent": stages["equivalent"], "checks": {}}
        require_conclusion(len(members) == stages["not_equivalent"],
                           f"the evaluated {kind} sources are the non-equivalent ones of the funnel")
        for check in checks:
            if f"caught_{check}" not in stages:
                continue
            flags = [caught_flags(source, check, kind) for source in members]
            row = {"any": sum(any(item) for item in flags), "all": sum(all(item) for item in flags),
                   "pairs": sum(sum(item) for item in flags)}
            require_conclusion(row["any"] == stages[f"caught_{check}"],
                               f"the per-condition decisions of {check} reproduce the funnel count for {kind}")
            out[kind]["checks"][check] = row
    return out


def clean_alarms(learner):
    """Deterministic alarms on the clean pipeline (count, cases) and the two calibrated alarms at the 5% level."""
    deterministic = [(row["count"], row["cases"]) for condition in learner["clean"].values()
                     for row in condition["alarms"].values()]
    level = {alarm: learner["curves"][alarm]["false_alarm"]["intervals"]["12"] for alarm in ("loss", "answer_key")}
    return {"deterministic_alarms": sum(count for count, _ in deterministic),
            "deterministic_cases": sorted({cases for _, cases in deterministic}),
            "conditions": len(learner["clean"]), **level}


# Levels k/240 compared on the detection curves, k = 1, ..., CURVE_LEVELS: up to a 10% level.
CURVE_LEVELS = 24
CURVE_LEVEL = 12  # 12/240, the 5% level of every calibrated alarm


def curve_summary(ridge):
    """The two alarms on the plan's detection curves, and a paired sign test of the mutants' rates at 5%.

    The plan (part_1.curves) defines each source's curve as the alarm rate of each non-equivalent mutant among
    its evaluated cases, pooled over the conditions and averaged over the mutants. The rates at the 5% level are
    rebuilt here from the per-mutant alarm counts and must reproduce the saved curve. The sign test was added
    after the results were known.
    """
    curves = ridge["curves"]
    out = {"false_alarm": {alarm: curves[alarm]["false_alarm"]["intervals"][str(CURVE_LEVEL)]
                           for alarm in ("answer_key", "loss")}, "sources": {}}
    for kind in KINDS:
        rates = []
        for source in ridge["sources"]:
            if not source.get("conditions") or kind not in kinds_of(source):
                continue
            rows = {alarm: [row["statistical"][alarm] for row in source["conditions"].values()]
                    for alarm in ("answer_key", "loss")}
            cases = {alarm: sum(row["cases"] for row in found) for alarm, found in rows.items()}
            if cases["loss"] and cases["answer_key"]:
                rates.append({alarm: sum(row["alarms"] for row in found) / cases[alarm]
                              for alarm, found in rows.items()})
        mean = {alarm: sum(rate[alarm] for rate in rates) / len(rates) for alarm in ("answer_key", "loss")}
        saved = {alarm: curves[alarm]["detection"][kind]["pooled"] for alarm in ("answer_key", "loss")}
        for alarm in mean:
            if abs(mean[alarm] - saved[alarm][CURVE_LEVEL - 1]) > 1e-12:
                raise ValueError(f"The {alarm} detection curve of {kind} does not match its per-mutant alarms")
        more = sum(rate["answer_key"] > rate["loss"] for rate in rates)
        less = sum(rate["answer_key"] < rate["loss"] for rate in rates)
        out["sources"][kind] = {
            "mutants": len(rates), **mean, "more": more, "less": less, "ties": len(rates) - more - less,
            "p_value": binomtest(more, more + less, 0.5).pvalue if more + less else 1.0,
            "above_everywhere": all(key > loss for key, loss in zip(saved["answer_key"][:CURVE_LEVELS],
                                                                     saved["loss"][:CURVE_LEVELS]))}
    return out


def part_1_summary(records):
    ridge = records["parts"]["part-1"]["ridge"]
    funnel = ridge["funnel"]["cosmic_ray"]
    summary = {"caught": caught_summary(ridge, PART_1_CHECKS), "clean": clean_alarms(ridge),
               "generated": funnel["stages"]["generated"],
               "raise_on_every_input": funnel["not_runnable_reasons"].get("exception on every input", 0),
               "not_runnable": funnel["stages"]["run"] - funnel["stages"]["runnable"],
               "screen_misses": sum(ridge["funnel"][kind]["screen_misses"] for kind in KINDS),
               "equivalent_at": {size: row["equivalent"] for size, row in funnel["equivalence_sensitivity"].items()},
               "subject_lines": records["subject_lines"], "curves": curve_summary(ridge)}
    members = [source for source in ridge["sources"] if source.get("conditions") and "cosmic_ray" in kinds_of(source)]
    groups = {"loop": ("predict",), "scaling": ("apply_scaler", "invert_scaler"),
              "lags": ("training_matrix", "prediction_row", "fit_scaler")}
    summary["by_function"] = {}
    for name, functions in groups.items():
        inside = [source for source in members
                  if next(label for label in source["labels"] if label["kind"] == "cosmic_ray")["definition"]
                  in functions]
        summary["by_function"][name] = {
            "mutants": len(inside),
            "scalar_shift": sum(any(caught_flags(source, "scalar_shift", "cosmic_ray")) for source in inside),
            "target_shift": sum(any(caught_flags(source, "target_shift", "cosmic_ray")) for source in inside)}
    require_conclusion(sum(row["mutants"] for row in summary["by_function"].values()) == len(members),
                       "the three groups of functions hold every evaluated Cosmic Ray mutant")
    catalogue = {}
    for source in ridge["sources"]:
        for label in source["labels"]:
            if label["kind"] == "catalogue":
                catalogue[label["label"]] = None if not source.get("conditions") else {
                    check: sum(caught_flags(source, check, "catalogue")) for check in PART_1_CHECKS}
    summary["catalogue"] = catalogue
    summary["unpaired"] = [source["id"] for source in members
                           if not any(row["statistical"]["paired"]["cases"] for row in source["conditions"].values())]
    # Pairs of a mutant and a condition where the mutant returned no forecast, so only the output checks could run.
    raised = [row for source in members for row in source["conditions"].values()
              if row["deterministic"]["second_implementation"]["cases"] == 0]
    summary["raised_pairs"] = len(raised)
    summary["raised_pairs_output"] = sum(bool(row["decisions"]["output"]["caught"]) for row in raised)
    summary["raised_mutants"] = len({source["id"] for source in members for row in source["conditions"].values()
                                     if row["deterministic"]["second_implementation"]["cases"] == 0})
    # The generated mutants the output checks flagged: in how many conditions, and how each failed there.
    flagged = [source for source in members if any(caught_flags(source, "output", "cosmic_ray"))]
    summary["output_flagged"] = sorted(
        ({"conditions": sum(caught_flags(source, "output", "cosmic_ray")),
          "raised_every_case": sum(row["raised"] == row["completed"] > 0 for row in source["conditions"].values()),
          "no_forecast_every_case": sum(row["raised"] == 0 and row["unevaluable"] == row["completed"] > 0
                                        for row in source["conditions"].values())}
         for source in flagged), key=lambda row: row["conditions"])
    return summary


def part_2_summary(records):
    results = records["parts"]["part-2"]
    definitions = {source["id"]: next(label for label in source["labels"]
                                      if label["kind"] == "cosmic_ray").get("definition")
                   for source in records["parts"]["part-1"]["ridge"]["sources"] if "cosmic_ray" in kinds_of(source)}
    summary = {"classification": results["shift_classification"], "learners": {}}
    for name in LEARNERS:
        learner = results["learners"][name]
        screen = {key: entry["sizes"]["24"] for key, entry in learner["generic_screen"].items()}
        unchanged = [key for key, entry in screen.items() if entry["runnable"] and entry["equivalent"]]
        summary["learners"][name] = {
            "caught": caught_summary(learner, PART_2_CHECKS), "clean": clean_alarms(learner),
            "screened": len(screen), "not_runnable": sum(not entry["runnable"] for entry in screen.values()),
            "equivalent": len(unchanged),
            "equivalent_in_scaling": sum(definitions[key] in SCALING_FUNCTIONS for key in unchanged),
            "selected": list(learner["generic_selected"]),
            "shift_caught": sorted(
                source["id"] for source in learner["sources"]
                if source.get("conditions") and "cosmic_ray" in kinds_of(source)
                and any(any(caught_flags(source, check, "cosmic_ray"))
                        for check in ("scalar_shift", "target_shift", "calibrated_shift")
                        if check in next(iter(source["conditions"].values()))["decisions"])),
            "screen_misses": sum(learner["funnel"][kind]["screen_misses"] for kind in KINDS),
            "stopped": sum(bool(row["timed_out"] or row["crashed"] or row["not_evaluated"])
                           for source in learner["sources"] for row in (source.get("conditions") or {}).values())}
    window = results["learners"]["mlp_window_standardized"]
    shift = [row["calibrated_shift"] for row in window["clean"].values()]
    decided = [row["statistical"]["calibrated_shift"] for source in window["sources"]
               for row in (source.get("conditions") or {}).values()]
    decided = [row for row in decided if row["cases"]]
    summary["calibrated_shift"] = {
        "clean": rate(sum(row["fails"] for row in shift), sum(row["cases"] for row in shift)),
        "clean_errors": sum(row["errors"] for row in shift),
        "mutants": rate(sum(row["alarms"] for row in decided), sum(row["cases"] for row in decided)),
        "pairs": len(decided), "pairs_unadjusted": sum(row["p_value"] <= 0.05 for row in decided),
        "evaluated_sources": sum(bool(source.get("conditions")) for source in window["sources"]),
        "shared_sources": sum(bool(source.get("conditions")) and SHARED <= kinds_of(source)
                              for source in window["sources"])}
    rows = {(row["learner"], row["subject"], row["phase"], row["stage"]): row for row in records["warnings"]["part-2"]}
    categories = set(next(iter(rows.values()))) - {"learner", "subject", "phase", "stage", "records",
                                                    "records_with_warnings"}
    evaluation = rows["mlp_window_standardized", "clean", "full", "evaluation"]
    raw = [rows["mlp_raw", "clean", "full", stage] for stage in ("calibration", "evaluation")]
    summary["warnings"] = {
        "categories": sorted(categories),
        "window_cases": int(evaluation["records"]), "window_cases_warned": int(evaluation["records_with_warnings"]),
        "window_warnings": int(evaluation["ConvergenceWarning"]),
        "window_clean_always": all(row["records"] == row["records_with_warnings"] for key, row in rows.items()
                                   if key[:2] == ("mlp_window_standardized", "clean")),
        "raw_cases": sum(int(row["records"]) for row in raw),
        "raw_cases_warned": sum(int(row["records_with_warnings"]) for row in raw),
        "others_warned": sum(int(row["records_with_warnings"]) for key, row in rows.items()
                             if key[0] in ("hgb", "ridge"))}
    return summary


def part_3_summary(records):
    analysis = records["parts"]["part-3"]["analysis"]
    variants = {row["variant"]: row for row in analysis["variant_summaries"]}
    conditions = {(row["variant"], row["condition"]): row for row in analysis["condition_summaries"]}
    return {"suites": analysis["suites"], "alpha": analysis["alpha"], "variants": variants,
            "conditions": conditions, "condition_ids": list(analysis["conditions"])}


def part_4_summary(records):
    cells = records["parts"]["part-4"]["cells"]
    on_margin = [cell for cell in cells if cell["multiple"] == 1.0]
    summary = {"cells": len(cells), "repetitions": sorted({cell["repetitions"] for cell in cells}),
               "on_margin": on_margin, "all_cells": cells, "verdicts": {}}
    for verdict in ("FAIL", "WITHIN_TOLERANCE"):
        counts = [cell["verdicts"][verdict]["count"] for cell in on_margin]
        above = [cell for cell in on_margin if cell["verdicts"][verdict]["ci95"][0] > 0.05]
        summary["verdicts"][verdict] = {
            "low": min(counts), "high": max(counts), "above": len(above),
            "above_inflated": sum(cell["direction"] == "inflate" for cell in above),
            "above_dependent": sum(cell["condition"] in ("negative_ar1", "correlated_random_walk") for cell in above),
            "above_cells": above}
    summary["within_beyond"] = max(cell["verdicts"]["WITHIN_TOLERANCE"]["count"] for cell in cells
                                   if cell["multiple"] > 1.0)
    summary["within_beyond_multiple"] = min(cell["multiple"] for cell in cells if cell["multiple"] > 1.0)
    summary["fail_below"] = max(cell["verdicts"]["FAIL"]["count"] for cell in cells if cell["multiple"] < 1.0)
    at_zero = {}
    for cell in cells:
        if cell["multiple"] == 0.0:
            key = (cell["margin"], cell["n_paths"])
            found = at_zero.setdefault(key, {"count": 0, "n": 0})
            found["count"] += cell["verdicts"]["WITHIN_TOLERANCE"]["count"]
            found["n"] += cell["repetitions"]
    summary["at_zero"] = at_zero
    # The mean of the estimator against the squared distance, in standard errors of that mean, per cell.
    summary["bias_z"] = [(cell["mean_T"] - cell["d_squared"]) / (stdev(cell["T"]) / cell["repetitions"] ** 0.5)
                         for cell in cells]
    summary["reading"] = margin_reading(summary)
    return summary


def part_5_summary(records):
    results = records["parts"]["part-5"]
    rows = {(row["pattern"], row["noise_sd"]): row for row in results["table"]}
    medians = {key: row["primary_ratio"]["median"] for key, row in rows.items()}
    stationary = [medians[key] for key in rows if key[0] in STATIONARY]
    return {"rows": rows, "order": list(dict.fromkeys(row["pattern"] for row in results["table"])),
            "noise": sorted({row["noise_sd"] for row in results["table"]}),
            "series": sorted({row["series"] for row in results["table"]}),
            "medians": medians, "stationary_low": min(stationary), "stationary_high": max(stationary),
            "undefined": sum(row[name] for row in rows.values()
                             for name in ("primary_undefined", "history_undefined", "wpe_undefined")),
            "correlations": results["correlations"]}


def zoo_summary(records):
    models = list(records["zoo"])
    cells, marks, failed = {}, {}, 0
    for model, rows in records["zoo"].items():
        for row in rows:
            key = (row["pattern"], float(row["noise_sd"]))
            cells[model, key] = float(row["score"])
            mark = float(row["attainable"])
            if marks.setdefault(key, mark) != mark:
                raise ValueError("The scorecards disagree on a row's attainable mark")
            failed += row["failed_checks"] not in ("", "0", "[]")
            if int(row["instances"]) != 30:
                raise ValueError(f"{model}: not 30 instances per cell")
    order = list(dict.fromkeys(row["pattern"] for row in records["zoo"][models[0]]))
    noise = sorted({key[1] for key in marks})
    pretrained = records["zoo_manifests"][PRETRAINED]
    if sorted(pattern for group in PRETRAINING_OVERLAP.values() for pattern in group) != sorted(order):
        raise ValueError("The declared overlap does not place every kind of series once")
    groups = {name: [cells[PRETRAINED, (pattern, sd)] for pattern in patterns for sd in noise]
              for name, patterns in PRETRAINING_OVERLAP.items()}
    lowest = min((key for key in marks), key=lambda key: cells[PRETRAINED, key])
    above = [score - marks[key] for (model, key), score in cells.items() if score > marks[key]]
    return {"models": models, "cells": cells, "marks": marks, "failed": failed, "order": order, "noise": noise,
            "above_mark": len(above), "above_mark_most": max(above, default=0.0),
            "pretrained": {"revision": pretrained["pretrained_environment"]["resolved_commit"],
                           "torch": pretrained["pretrained_environment"]["torch_version"],
                           "threads": pretrained["pretrained_environment"]["torch_threads"],
                           "commit": pretrained["timegym_commit"], "groups": groups, "lowest": lowest}}


def summarize(records):
    """Every number the manuscript takes from the Study 3 records."""
    pythons = sorted({manifest["python"] for manifest in records["manifests"].values()})
    libraries = ("numpy", "pandas", "scipy", "scikit-learn")
    versions = {name: sorted({manifest["versions"][name] for manifest in records["manifests"].values()})
                for name in libraries}
    return {"part_1": part_1_summary(records), "part_2": part_2_summary(records),
            "part_3": part_3_summary(records), "part_4": part_4_summary(records),
            "part_5": part_5_summary(records), "zoo": zoo_summary(records),
            "records": {"mutant_sources": len(records["mutants"]["sources"]), "pythons": pythons,
                        "mutant_labels": sum(len(source["labels"]) for source in records["mutants"]["sources"]),
                        # Sources that are both a catalogue mutant and a Study 2 bug (same_source_as in the plan).
                        "shared_sources": sum(SHARED <= kinds_of(source) for source in records["mutants"]["sources"]),
                        "versions": versions}}


def margin_reading(summary):
    """How the jackknife standard error relates to the estimate (a reading made after the run)."""
    def correlation(first, second):
        mean_first, mean_second = sum(first) / len(first), sum(second) / len(second)
        cross = sum((a - mean_first) * (b - mean_second) for a, b in zip(first, second))
        return cross / (sum((a - mean_first) ** 2 for a in first) * sum((b - mean_second) ** 2 for b in second)) ** 0.5

    inflated = [cell for cell in summary["on_margin"] if cell["direction"] == "inflate"]
    shrunk = [cell for cell in summary["on_margin"] if cell["direction"] == "shrink"]
    ratios = sorted(sum(cell["standard_error"]) / len(cell["standard_error"]) / stdev(cell["T"])
                    for cell in summary["all_cells"])
    middle = len(ratios) // 2
    return {"ratio_median": (ratios[middle - 1] + ratios[middle]) / 2 if len(ratios) % 2 == 0 else ratios[middle],
            "inflated": [correlation(cell["T"], cell["standard_error"]) for cell in inflated],
            "shrunk": [correlation(cell["T"], cell["standard_error"]) for cell in shrunk]}


def check_study3_conclusions(summary):
    """Check every statement the manuscript makes from the Study 3 records."""
    first, second = summary["part_1"], summary["part_2"]
    ray, catalogue, bugs = (first["caught"][kind] for kind in KINDS)
    require_conclusion(first["not_runnable"] == first["raise_on_every_input"]
                       and first["generated"] == first["not_runnable"] + ray["runnable"]
                       and ray["runnable"] == ray["equivalent"] + ray["mutants"],
                       "every generated mutant raises on every input, is equivalent, or changes a forecast")
    require_conclusion(first["screen_misses"] == 0 and len(set(first["equivalent_at"].values())) == 1,
                       "no equivalent source differs on an evaluation case, and 6, 24 and 48 screening inputs "
                       "give the same number of equivalent mutants")
    require_conclusion(catalogue["equivalent"] == 1 and bugs["equivalent"] == 0
                       and first["catalogue"]["target_scaler_reused_across_contexts"] is None,
                       "the one equivalent catalogue mutant reuses the target scaler, and no Study 2 bug is "
                       "equivalent")
    for kind in KINDS:
        checks = first["caught"][kind]["checks"]
        require_conclusion(checks["second_implementation"]["any"] == first["caught"][kind]["mutants"],
                           f"the second implementation caught every non-equivalent {kind} source")
        require_conclusion(checks["answer_key"]["any"] >= checks["loss"]["any"]
                           and checks["answer_key"]["pairs"] > checks["loss"]["pairs"],
                           f"the answer-key alarm caught at least as many {kind} sources as the loss alarm, "
                           "in more pairs")
        require_conclusion(checks["output"]["any"] <= checks["scalar_shift"]["any"] <= checks["target_shift"]["any"]
                           < checks["second_implementation"]["any"],
                           f"for {kind}: output checks, common shift, per-series shift and second implementation "
                           "catch in that order")
    order = [ray["checks"][check]["any"]
             for check in ("output", "scalar_shift", "loss", "answer_key", "paired", "second_implementation")]
    require_conclusion(all(low < high for low, high in zip(order, order[1:])),
                       "on the generated mutants the output checks caught fewest, then the shift checks, the loss "
                       "alarm, the answer-key alarm, the paired check and the second implementation")
    require_conclusion(ray["checks"]["second_implementation"]["pairs"] + first["raised_pairs"] == ray["pairs"]
                       and first["raised_pairs_output"] == first["raised_pairs"],
                       "the pairs the second implementation did not flag returned no forecast and were reported "
                       "by the output checks")
    require_conclusion(2 * ray["checks"]["scalar_shift"]["any"] == ray["mutants"]
                       and ray["checks"]["target_shift"]["any"] == ray["checks"]["scalar_shift"]["any"],
                       "each shift check caught half of the generated mutants")
    require_conclusion(ray["checks"]["scalar_shift"]["any"] / ray["mutants"]
                       > catalogue["checks"]["target_shift"]["any"] / catalogue["mutants"],
                       "the shift checks caught a larger share of the generated mutants than of the catalogue")
    require_conclusion(all(ray["checks"][alarm]["pairs"] / ray["pairs"]
                           > catalogue["checks"][alarm]["pairs"] / catalogue["pairs"]
                           for alarm in ("loss", "answer_key")),
                       "the two alarms caught the generated mutants in a larger share of the conditions than the "
                       "catalogue mutants")
    require_conclusion(ray["mutants"] - ray["checks"]["paired"]["any"] == len(first["unpaired"]) == 1,
                       "the paired check missed only the generated mutant that has no evaluable case")
    curves = first["curves"]
    for kind in KINDS:
        row = curves["sources"][kind]
        require_conclusion(row["above_everywhere"] and row["less"] == 0,
                           f"for {kind} the answer-key alarm's detection curve lies above the loss alarm's at every "
                           "level up to 10%, and no mutant has a lower answer-key rate at 5%")
    require_conclusion(curves["sources"]["cosmic_ray"]["p_value"] < 1e-8
                       and curves["sources"]["catalogue"]["p_value"] < 0.001
                       and binomtest(curves["sources"]["study2"]["mutants"], curves["sources"]["study2"]["mutants"],
                                     0.5).pvalue > 0.05,
                       "the sign test separates the alarms on the generated and catalogue mutants, and the four "
                       "Study 2 bugs are too few for it")
    require_conclusion(all(row["ci95"][0] <= 0.05 <= row["ci95"][1] for row in curves["false_alarm"].values()),
                       "at the 5% level both alarms fired on the bug-free pipeline about as often as their level")
    records = summary["records"]
    require_conclusion(records["shared_sources"] == 3
                       and records["mutant_labels"] == sum(first["caught"][kind]["generated"] for kind in KINDS)
                       and records["mutant_sources"] == records["mutant_labels"] - records["shared_sources"],
                       "three of the four Study 2 bugs are the same code as catalogue mutants, so the three sources "
                       "hold that many fewer distinct mutants than their sizes add up to")
    shift = second["calibrated_shift"]
    window = second["learners"]["mlp_window_standardized"]["caught"]
    require_conclusion(shift["shared_sources"] == 2
                       and sum(window[kind]["mutants"] for kind in KINDS) - 2 == shift["evaluated_sources"],
                       "with the window-standardized perceptron two evaluated Study 2 bugs are the same code as "
                       "catalogue mutants, so the learners table counts two more than the distinct mutants")
    flagged = first["output_flagged"]
    require_conclusion(len(flagged) == ray["checks"]["output"]["any"] == 3
                       and [row["conditions"] for row in flagged] == [4, 4, 6]
                       and all(row["raised_every_case"] == 4 for row in flagged[:2])
                       and flagged[2]["no_forecast_every_case"] == 6,
                       "the output checks flagged three generated mutants: two that raised an exception on every "
                       "case of four of the six conditions and one that returned no forecast in any condition")
    groups = first["by_function"]
    require_conclusion(groups["loop"]["scalar_shift"] == groups["loop"]["target_shift"] == groups["loop"]["mutants"]
                       and groups["lags"]["scalar_shift"] == groups["lags"]["target_shift"] == 0
                       and groups["scaling"]["scalar_shift"] == groups["scaling"]["target_shift"],
                       "the shift checks caught every mutant of the forecasting loop and none of the lag "
                       "construction or the scaler fit")
    shifts = {name: (row["scalar_shift"], row["target_shift"]) for name, row in first["catalogue"].items() if row}
    both = {name for name, (scalar, _) in shifts.items() if scalar}
    target_only = {name for name, (scalar, target) in shifts.items() if target and not scalar}
    require_conclusion(both == {"inverse_transform_skipped", "inverse_transform_applied_twice"}
                       and target_only == {"target_columns_swapped", "series_columns_swapped_prediction"},
                       "the common shift check caught only the two inverse-transform mutants of the catalogue, and "
                       "the per-series check those and the two column swaps")
    for name, clean in [("ridge", first["clean"])] + [(name, second["learners"][name]["clean"]) for name in LEARNERS]:
        require_conclusion(clean["deterministic_alarms"] == 0 and clean["deterministic_cases"] == [332],
                           f"no deterministic check alarmed on the clean {name} pipeline, on 332 cases a condition")
    require_conclusion(first["clean"]["loss"]["ci95"][0] <= 0.05 <= first["clean"]["loss"]["ci95"][1],
                       "the interval of the clean loss-alarm rate holds the nominal level")

    classes = second["classification"]
    expected = {"ridge": "exact", "hgb": "exact", "mlp_window_standardized": "in distribution",
                "mlp_raw": "not applicable"}
    require_conclusion({name: row["class"] for name, row in classes.items()} == expected,
                       "every learner has the shift class the protocol expected")
    learners = second["learners"]
    require_conclusion(len({tuple(row["selected"]) for row in learners.values()}) == 1
                       and len({(row["screened"], row["not_runnable"], row["equivalent"],
                                 row["equivalent_in_scaling"]) for row in learners.values()}) == 1,
                       "the three learners screened and selected the same generated mutants")
    require_conclusion(all(row["caught"]["cosmic_ray"]["mutants"] == 12 and row["screen_misses"] == 0
                           and row["stopped"] == 0 for row in learners.values()),
                       "each learner evaluated 12 generated mutants, without a time-out, a crash or a screen miss")
    require_conclusion(all(row["caught"]["catalogue"]["equivalent"] == 4 and row["caught"]["study2"]["equivalent"] == 1
                           for row in learners.values()),
                       "four catalogue mutants and one Study 2 bug are equivalent for each learner without scaling")
    shift = second["calibrated_shift"]
    window = learners["mlp_window_standardized"]["caught"]
    require_conclusion(all(window[kind]["checks"]["calibrated_shift"]["any"] == 0 for kind in KINDS),
                       "the calibrated shift check caught no mutant")
    require_conclusion(shift["clean"]["ci95"][0] <= 0.05 <= shift["clean"]["ci95"][1] and shift["clean_errors"] == 0,
                       "the calibrated shift check kept its level on the clean pipeline")
    require_conclusion(shift["pairs_unadjusted"] <= 0.05 * shift["pairs"],
                       "unadjusted rejections of the calibrated shift check are no more frequent than its level")
    require_conclusion(shift["mutants"]["ci95"][0] <= 0.05 <= shift["mutants"]["ci95"][1],
                       "on the mutants' cases the calibrated shift check failed at its clean rate")
    require_conclusion(learners["hgb"]["shift_caught"] and not learners["mlp_window_standardized"]["shift_caught"]
                       and set(learners["hgb"]["shift_caught"]) <= set(learners["mlp_window_standardized"]["selected"]),
                       "the calibrated shift check caught none of the generated mutants that the exact shift "
                       "checks caught with gradient boosting, on the same mutants")
    others = [learners[name]["caught"] for name in ("hgb", "mlp_raw")]
    require_conclusion(all(window[kind]["checks"]["paired"]["any"] < other[kind]["checks"]["paired"]["any"]
                           for other in others for kind in ("cosmic_ray", "catalogue"))
                       and len({(other["cosmic_ray"]["checks"]["paired"]["any"],
                                 other["catalogue"]["checks"]["paired"]["any"]) for other in others}) == 1,
                       "the paired check caught fewer generated and catalogue mutants with the window-standardized "
                       "perceptron than with either other learner, which agree")
    warned = second["warnings"]
    require_conclusion(warned["categories"] == ["ConvergenceWarning"] and warned["window_clean_always"]
                       and warned["window_cases"] == warned["window_cases_warned"]
                       and warned["window_warnings"] == 41 * warned["window_cases"] and warned["others_warned"] == 0,
                       "every fit of the clean window-standardized perceptron stopped at its iteration limit, and "
                       "gradient boosting and Ridge raised no warning")
    boosting = learners["hgb"]["caught"]
    require_conclusion(2 * boosting["cosmic_ray"]["checks"]["scalar_shift"]["any"] == boosting["cosmic_ray"]["mutants"]
                       and boosting["catalogue"]["checks"]["scalar_shift"]["any"] == 0,
                       "on gradient boosting the common shift check caught half of the generated mutants and no "
                       "catalogue mutant")

    third = summary["part_3"]
    clean, shuffle, spread = (third["variants"][name] for name in ("clean", "partial_shuffle", "reduced_spread"))
    flagged = {name: {method: row["suites_flagged"][method]["count"] for method in ("raw", "holm", "fisher")}
               for name, row in third["variants"].items()}
    require_conclusion(flagged["clean"]["holm"] <= flagged["clean"]["fisher"] < flagged["clean"]["raw"],
                       "on clean suites Fisher's combination flags more suites than Holm and fewer than no correction")
    low, high = clean["suites_flagged"]["fisher"]["ci95"]
    require_conclusion(low <= third["alpha"] <= high,
                       "the interval of Fisher's clean false-alarm rate holds the nominal level")
    require_conclusion(clean["suites_flagged"]["raw"]["ci95"][0] > third["alpha"],
                       "without a correction the suite-level false-alarm rate is above the nominal level")
    require_conclusion(set(flagged["partial_shuffle"].values()) == {third["suites"]},
                       "every method flags every suite under the partial shuffle")
    require_conclusion(flagged["reduced_spread"]["fisher"] == flagged["reduced_spread"]["raw"] == third["suites"]
                       and flagged["reduced_spread"]["holm"] < third["suites"],
                       "under the reduced spread Fisher's combination flags every suite and Holm does not")
    require_conclusion(spread["suites_flagged"]["holm"]["ci95"][1] < spread["suites_flagged"]["fisher"]["ci95"][0],
                       "the intervals of Holm and Fisher under the reduced spread do not overlap")

    fourth = summary["part_4"]
    fail, within = fourth["verdicts"]["FAIL"], fourth["verdicts"]["WITHIN_TOLERANCE"]
    require_conclusion(len(fourth["on_margin"]) == 32 and fourth["repetitions"] == [381] and fourth["cells"] == 240,
                       "32 of the 240 cells have the distance on the margin, each with 381 repetitions")
    require_conclusion(fail["above"] <= 1 and within["above"] >= len(fourth["on_margin"]) // 2,
                       "FAIL keeps its level on the margin in all cells but at most one; WITHIN_TOLERANCE exceeds "
                       "it in at least half")
    require_conclusion(max(abs(value) for value in fourth["bias_z"]) < 3,
                       "the mean of the estimator is within three standard errors of the squared distance in "
                       "every cell")
    reading = fourth["reading"]
    require_conclusion(min(reading["inflated"]) > 0.8 and max(reading["shrunk"]) < min(reading["inflated"])
                       and 0.95 < reading["ratio_median"] < 1.15,
                       "with an inflated spread the jackknife standard error moves with the estimate, while its "
                       "typical size is close to the standard deviation of the estimator")

    fifth = summary["part_5"]
    medians = fifth["medians"]
    require_conclusion(0.5 <= fifth["stationary_low"] and fifth["stationary_high"] < 1.0 and fifth["undefined"] == 0,
                       "on the eight stationary rows the median ratio of the spectral bound to the exact floor is "
                       "below 1 and within the expected range")
    require_conclusion(all(medians[pattern, sd] > 1.5 for pattern in ("trend", "trend_seasonal")
                           for sd in fifth["noise"]),
                       "on the four rows with a trend the spectral bound is far above the exact floor")
    require_conclusion(all(0.5 < medians[pattern, sd] < 1.5 for pattern in ("seasonal", "level_shift")
                           for sd in fifth["noise"]),
                       "on the seasonal and level-shift rows the spectral bound is close to the exact floor, where "
                       "the protocol expected it to be off")
    rows = fifth["rows"]
    top = sorted(rows, key=lambda key: -rows[key]["median_wpe"])[:4]
    require_conclusion({pattern for pattern, _ in top} == {"noise", "level"},
                       "weighted permutation entropy is highest on the pure-noise and fixed-level rows")
    correlations = fifth["correlations"]
    require_conclusion(correlations["wpe_vs_scale_free_floor"]["rho"] > correlations["wpe_vs_floor"]["rho"] > 0
                       and correlations["wpe_vs_scale_free_floor"]["p_value"] < 0.05,
                       "the entropy follows the scale-free floor more closely than the floor itself")

    zoo = summary["zoo"]
    require_conclusion(zoo["failed"] == 0 and len(zoo["models"]) == 9 and len(zoo["marks"]) == 20,
                       "nine models are scored on the 20 cells and no check failed for any of them")
    require_conclusion(0 < zoo["above_mark"] <= 0.1 * len(zoo["cells"]) and zoo["above_mark_most"] < 2,
                       "a few model cells score above their row's attainable mark, none by two points or more")
    groups = zoo["pretrained"]["groups"]
    require_conclusion(zoo["pretrained"]["lowest"][0] in PRETRAINING_OVERLAP["resembling"]
                       and min(groups["resembling"]) < min(groups["not_contained"])
                       and max(groups["resembling"]) > max(groups["not_contained"]),
                       "the pretrained model's lowest score is on a kind of series declared as resembling its "
                       "synthetic pretraining data, and its scores on those kinds span its scores on the kinds "
                       "that data do not contain")
    require_conclusion(len(summary["records"]["pythons"]) == 1
                       and all(len(found) == 1 for found in summary["records"]["versions"].values()),
                       "the five parts ran with one Python version and one version of each library")


def _percent(value, digits=1):
    return f"{100 * value:.{digits}f}"


def study3_macros(summary):
    """Macro name to value for every number the hand-written prose takes from the Study 3 records."""
    check_study3_conclusions(summary)
    first, second, third = summary["part_1"], summary["part_2"], summary["part_3"]
    fourth, fifth, zoo = summary["part_4"], summary["part_5"], summary["zoo"]
    ray, catalogue = first["caught"]["cosmic_ray"], first["caught"]["catalogue"]
    shift, learners = second["calibrated_shift"], second["learners"]
    window, boosting = learners["mlp_window_standardized"]["caught"], learners["hgb"]["caught"]
    variants = third["variants"]
    within, curves = fourth["verdicts"]["WITHIN_TOLERANCE"], first["curves"]["sources"]
    low, high = zoo["noise"]

    def score(model, pattern, noise=low):
        return f"{zoo['cells'][model, (pattern, noise)]:.0f}"

    return {
        "ThirdSubjectLines": first["subject_lines"], "ThirdMutantSources": summary["records"]["mutant_sources"],
        "ThirdZooCells": len(zoo["cells"]), "ThirdZooAboveMark": zoo["above_mark"],
        "ThirdZooAboveMarkMost": f"{zoo['above_mark_most']:.1f}",
        "ThirdPython": summary["records"]["pythons"][0],
        "ThirdGenerated": first["generated"], "ThirdCrashing": first["not_runnable"],
        "ThirdEquivalent": ray["equivalent"], "ThirdSilent": ray["mutants"],
        "ThirdCatalogueSilent": catalogue["mutants"],
        "ThirdOutputCaught": ray["checks"]["output"]["any"],
        "ThirdShiftCaught": ray["checks"]["scalar_shift"]["any"],
        "ThirdSecondCaught": ray["checks"]["second_implementation"]["any"],
        "ThirdLossCaught": ray["checks"]["loss"]["any"], "ThirdKeyCaught": ray["checks"]["answer_key"]["any"],
        "ThirdPairedCaught": ray["checks"]["paired"]["any"],
        "ThirdCatalogueShiftCaught": catalogue["checks"]["scalar_shift"]["any"],
        "ThirdCatalogueSeriesShiftCaught": catalogue["checks"]["target_shift"]["any"],
        "ThirdLoopMutants": first["by_function"]["loop"]["mutants"],
        "ThirdScalingMutants": first["by_function"]["scaling"]["mutants"],
        "ThirdScalingShiftCaught": first["by_function"]["scaling"]["scalar_shift"],
        "ThirdLagMutants": first["by_function"]["lags"]["mutants"],
        "ThirdLearnerMutants": boosting["cosmic_ray"]["mutants"],
        "ThirdCalibratedCleanPercent": _percent(shift["clean"]["rate"]),
        "ThirdCalibratedMutantPercent": _percent(shift["mutants"]["rate"]),
        "ThirdWindowPairedCaught": window["cosmic_ray"]["checks"]["paired"]["any"],
        "ThirdWindowCataloguePairedCaught": window["catalogue"]["checks"]["paired"]["any"],
        "ThirdOtherPairedCaught": boosting["cosmic_ray"]["checks"]["paired"]["any"],
        "ThirdOtherCataloguePairedCaught": boosting["catalogue"]["checks"]["paired"]["any"],
        "ThirdSuites": third["suites"],
        "ThirdCleanRawSuites": variants["clean"]["suites_flagged"]["raw"]["count"],
        "ThirdCleanFisherSuites": variants["clean"]["suites_flagged"]["fisher"]["count"],
        "ThirdSpreadHolmSuites": variants["reduced_spread"]["suites_flagged"]["holm"]["count"],
        "ThirdMarginCells": len(fourth["on_margin"]), "ThirdWithinAbove": within["above"],
        "ThirdWithinHighest": within["high"], "ThirdRepetitions": fourth["repetitions"][0],
        "ThirdSpectralLowest": f"{fifth['stationary_low']:.2f}",
        "ThirdSpectralHighest": f"{fifth['stationary_high']:.2f}",
        "ThirdSpectralTrend": f"{fifth['medians']['trend', 0.5]:.0f}",
        "ThirdEntropyRho": f"{fifth['correlations']['wpe_vs_scale_free_floor']['rho']:.2f}",
        "ThirdCurveKeyGenerated": _percent(curves["cosmic_ray"]["answer_key"], 0),
        "ThirdCurveErrorGenerated": _percent(curves["cosmic_ray"]["loss"], 0),
        "ThirdCurveKeyCatalogue": _percent(curves["catalogue"]["answer_key"], 0),
        "ThirdCurveErrorCatalogue": _percent(curves["catalogue"]["loss"], 0),
        "ThirdCurveKeyClean": _percent(first["curves"]["false_alarm"]["answer_key"]["rate"]),
        "ThirdCurveErrorClean": _percent(first["curves"]["false_alarm"]["loss"]["rate"]),
        "ThirdSignMore": curves["cosmic_ray"]["more"], "ThirdSignTies": curves["cosmic_ray"]["ties"],
        "ThirdZooBoostingTrend": score("hgb_lags", "trend"), "ThirdZooBoostingShift": score("hgb_lags", "level_shift"),
        "ThirdZooThetaShift": score("theta", "level_shift"), "ThirdZooEtsCycles": score("ets", "cycles"),
        "ThirdZooCyclesMark": f"{zoo['marks']['cycles', low]:.0f}",
        "ThirdZooLastWalk": score("last_value", "random_walk"),
        "ThirdZooPerceptronWalk": score("mlp_lags", "random_walk"),
        "ThirdZooChronosNoise": score(PRETRAINED, "noise"),
        "ThirdZooChronosReversion": score(PRETRAINED, "mean_reverting", high),
        "ThirdZooChronosTrend": score(PRETRAINED, "trend"),
    }


def _cell(stat):
    """A rate as count/n with its Wilson 95% interval in percent."""
    low, high = stat["ci95"]
    return f"{stat['count']}/{stat['n']} [{100 * low:.1f}, {100 * high:.1f}]"


def _table(caption, label, columns, head, body, size="small"):
    lines = [rf"\begin{{table}}[htbp]\centering\{size}", "", rf"\caption{{{caption}}}", "",
             rf"\label{{{label}}}", "", rf"\begin{{tabular}}{{{columns}}}\toprule", ""]
    lines += [line for row in head for line in (row, "")]
    lines += [line for row in body for line in (row, "")]
    lines.append(r"\bottomrule\end{tabular}\end{table}")
    return "\n".join(lines)


def _p_value(value):
    return "$p<10^{-8}$" if value < 1e-8 else f"$p={value:.1g}$"


def mutants_section(first):
    ray, catalogue, bugs = (first["caught"][kind] for kind in KINDS)
    groups, clean = first["by_function"], first["clean"]
    curves = first["curves"]
    ray_curve, catalogue_curve, bugs_curve = (curves["sources"][kind] for kind in KINDS)

    def pair(row):
        return f"{_percent(row['answer_key'])}\\% against {_percent(row['loss'])}\\%"

    def entry(kind, check):
        row = first["caught"][kind]["checks"][check]
        return f"{row['any']} ({row['pairs']})"

    body = [f"{CHECK_LABELS[check]} & " + " & ".join(entry(kind, check) for kind in KINDS) + r" \\"
            for check in PART_1_CHECKS]
    text = [
        r"\subsection{Study 3: generated bugs}",
        r"\label{sec:results-mutants}",
        "",
        f"Of the {first['generated']} mutants that Cosmic Ray generated, {first['not_runnable']} crash on every "
        f"input and {ray['equivalent']} of the other {ray['runnable']} return the clean forecast on all 24 "
        "screening inputs. Those also agreed with the clean pipeline on every evaluation series, and 6 or 48 "
        f"screening inputs single out the same ones. Of the {catalogue['generated']} catalogue bugs one changes "
        "nothing: with Ridge, a target scaler reused across histories is undone by its own inverse. "
        r"Table~\ref{tab:mutants} counts what each check caught.",
        "",
        _table(r"\textbf{Bugs caught in at least one of six conditions}, and in parentheses the pairs of a bug and "
               "a condition in which it was caught. Three of the four Study 2 bugs are the same code as catalogue "
               "bugs and count in both columns.",
               "tab:mutants", "@{}lrrr@{}",
               [r"\head{Check} & \head{Generated} & \head{Catalogue} & \head{Study 2} \\",
                f" & {ray['mutants']} ({ray['pairs']}) & {catalogue['mutants']} ({catalogue['pairs']}) & "
                f"{bugs['mutants']} ({bugs['pairs']}) \\\\ \\midrule"], body),
        "",
        f"The second implementation missed only the {first['raised_pairs']} pairs in which "
        f"{first['raised_mutants']} generated bugs returned no forecast, and there the output checks report them. "
        "On the detection curves of Figure~\\ref{fig:detection-curves}, at the 5\\% level, the answer-key alarm "
        f"flagged on average {pair(ray_curve)} of a generated bug's cases, {pair(catalogue_curve)} for the "
        f"catalogue and {pair(bugs_curve)} for the Study 2 bugs, each time against the error alarm. A sign test "
        "added after the results were known finds it higher for "
        f"{ray_curve['more']} generated bugs, lower for {ray_curve['less'] or 'none'} and equal for "
        f"{ray_curve['ties']} ({_p_value(ray_curve['p_value'])}), and higher for {catalogue_curve['more']} of "
        f"{catalogue_curve['mutants']} catalogue bugs and lower for {catalogue_curve['less'] or 'none'} "
        f"({_p_value(catalogue_curve['p_value'])}). On the bug-free pipeline the error alarm fired on "
        f"{_cell(clean['loss'])}\\% of the evaluation cases and the answer-key alarm on "
        f"{_cell(clean['answer_key'])}\\%. No other check fired there, on {clean['deterministic_cases'][0]} cases "
        "per condition.",
        "",
        "In the catalogue, shifting all series caught the two bugs of the inverse transform, and shifting each "
        "series caught those and the two column swaps. The other "
        f"{catalogue['mutants'] - catalogue['checks']['target_shift']['any']} passed both: lag window, lag order, "
        "recursion state, horizon index, seasonal period, dropped training rows and a reused feature scaler. The "
        f"generated bugs agree. The shift checks caught all {groups['loop']['mutants']} in the forecasting loop, "
        f"{groups['scaling']['scalar_shift']} of {groups['scaling']['mutants']} in the scaling and none of "
        f"{groups['lags']['mutants']} in the lags and the scaler fit.",
    ]
    return "\n".join(text)


def learners_section(second):
    classes, learners, shift, warned = (second[name] for name in ("classification", "learners", "calibrated_shift",
                                                                   "warnings"))

    def class_row(name):
        row = classes[name]
        calibrated = "---" if row["calibrated_cases"] is None else f"{row['calibrated_fails']}/{row['calibrated_cases']}"
        return (f"{LEARNER_LABELS[name]} & {row['public_pass']}/{row['public_cases']} & {calibrated} & "
                f"{CLASS_LABELS[row['class']]} \\\\")

    def entry(name, check):
        caught = learners[name]["caught"]
        if check not in caught["cosmic_ray"]["checks"]:
            return "---"
        return " / ".join(str(caught[kind]["checks"][check]["any"]) for kind in KINDS)

    first = learners[LEARNERS[0]]
    sizes = " / ".join(str(first["caught"][kind]["mutants"]) for kind in KINDS)
    body = [f"{CHECK_LABELS[check]} & " + " & ".join(entry(name, check) for name in LEARNERS) + r" \\"
            for check in PART_2_CHECKS]
    boosting, raw = learners["hgb"], learners["mlp_raw"]
    clean_cases = boosting["clean"]["deterministic_cases"][0] * boosting["clean"]["conditions"]
    text = [
        r"\subsection{Study 3: other learners}",
        r"\label{sec:results-learners}",
        "",
        r"Table~\ref{tab:shift-classes} classifies each learner on its clean pipeline, with 16 series in each of "
        "the six conditions. Every learner got the class that the plan expected.",
        "",
        _table(r"\textbf{How a bug-free pipeline responds when its history is raised by 10.} The shift check asks "
               "for the same forecast plus 10. The calibrated check asks only that the shifted forecast look like "
               "one more training run.",
               "tab:shift-classes", "@{}lrrl@{}",
               [r"\head{Learner} & \head{Shift check passes} & \head{Calibrated check fails} & \head{Class} "
                r"\\ \midrule"],
               [class_row(name) for name in ("ridge", *LEARNERS)]),
        "",
        "These learners run without the scaling step, so a bug in the scaling changes nothing. Of the first "
        f"{first['screened']} generated mutants in a seeded order, {first['not_runnable']} crash and "
        f"{first['equivalent']} change nothing, {first['equivalent_in_scaling']} of them in the scaling; the same "
        f"{first['caught']['cosmic_ray']['mutants']} remain for all three learners. So do "
        f"{first['caught']['catalogue']['mutants']} of the {first['caught']['catalogue']['generated']} catalogue "
        r"bugs and three of the four Study 2 bugs. Table~\ref{tab:learners} counts what was caught.",
        "",
        _table(r"\textbf{Bugs caught in at least one condition with each learner}, as generated / catalogue / Study "
               f"2 bugs, of {sizes}. A dash means that the check does not apply to the learner.",
               "tab:learners", "@{}lccc@{}",
               [r"\head{Check} & " + " & ".join(rf"\head{{{LEARNER_HEADS[name]}}}" for name in LEARNERS)
                + r" \\ \midrule"], body),
        "",
        "The calibrated shift check fired on "
        f"{_cell(shift['clean'])}\\% of the clean cases and on {shift['mutants']['count']:,} of "
        f"{shift['mutants']['n']:,} cases ({_percent(shift['mutants']['rate'])}\\%) of the "
        f"{shift['evaluated_sources']} distinct bugs. No bug was caught. Every training run of that perceptron "
        "stopped at its limit of 500 iterations, as did those behind "
        f"{warned['raw_cases_warned']} of the {warned['raw_cases']:,} clean cases of the perceptron on raw lags. "
        "Gradient boosting raised no warning, and its shift checks never fired on its "
        f"{clean_cases:,} clean cases.",
        "",
        "At the 5\\% level the error alarm fired on "
        + ", ".join(str(learners[name]["clean"]["loss"]["count"]) for name in LEARNERS[:-1])
        + f" and {raw['clean']['loss']['count']} of the {raw['clean']['loss']['n']} clean evaluation cases of "
        "gradient boosting, the perceptron on scaled lags and the one on raw lags, and the answer-key alarm on "
        + ", ".join(str(learners[name]["clean"]["answer_key"]["count"]) for name in LEARNERS[:-1])
        + f" and {raw['clean']['answer_key']['count']}.",
    ]
    return "\n".join(text)


def suites_section(third):
    variants = third["variants"]

    def flagged(name, method):
        return variants[name]["suites_flagged"][method]

    null_condition = third["condition_ids"][0]
    shuffled = third["conditions"]["partial_shuffle", null_condition]
    holm = [third["conditions"]["reduced_spread", name]["holm"]["count"] for name in third["condition_ids"]]
    body = [f"{VARIANT_LABELS[name]} & " + " & ".join(_cell(flagged(name, method))
                                                      for method in ("raw", "holm", "fisher")) + r" \\"
            for name in third["variants"]]
    text = [
        r"\subsection{Study 3: two questions about a suite}",
        r"\label{sec:results-suites}",
        "",
        r"Table~\ref{tab:suite-questions} gives the counts behind the left panel of "
        r"Figure~\ref{fig:measurement}. On the independent series, where the shuffle changes nothing, single tests "
        f"rejected in {shuffled['raw']['count']} suites and Holm in {shuffled['holm']['count']}. With the spread "
        f"too small in all four conditions, Holm named a given condition in {min(holm)} to {max(holm)} of "
        f"{third['suites']} suites.",
        "",
        _table(rf"\textbf{{Suites of four joint-spread checks flagged}}, of {third['suites']}, with Wilson 95\% "
               "intervals (percent). In the first row every flag is a false alarm.",
               "tab:suite-questions", "@{}lrrr@{}",
               [r"\head{Samples} & \head{Any single test} & \head{Holm} & \head{Fisher} \\ \midrule"], body),
    ]
    return "\n".join(text)


def margin_section(fourth):
    fail, within, reading = fourth["verdicts"]["FAIL"], fourth["verdicts"]["WITHIN_TOLERANCE"], fourth["reading"]
    cells = {(cell["condition"], cell["direction"], cell["margin"], cell["n_paths"]): cell
             for cell in fourth["on_margin"]}
    margins = sorted({key[2] for key in cells})
    paths = sorted({key[3] for key in cells})
    conditions = list(dict.fromkeys(cell["condition"] for cell in fourth["on_margin"]))

    def pair(condition, direction, margin, n_paths):
        cell = cells[condition, direction, margin, n_paths]["verdicts"]
        return f"{cell['FAIL']['count']} / {cell['WITHIN_TOLERANCE']['count']}"

    body = []
    for condition in conditions:
        for direction, label in (("shrink", "too narrow"), ("inflate", "too wide")):
            name = SUITE_CONDITIONS[condition] if direction == "shrink" else ""
            body.append(f"{name} & {label} & " + " & ".join(pair(condition, direction, margin, n_paths)
                                                           for margin in margins for n_paths in paths) + r" \\")
        body.append(r"\addlinespace")
    zero = fourth["at_zero"]

    def at_zero(margin, n_paths):
        return f"{zero[margin, n_paths]['count']:,}"

    repetitions = fourth["repetitions"][0]
    head = [" & & " + " & ".join(rf"\multicolumn{{{len(paths)}}}{{c}}{{\head{{Margin {margin:g}}}}}" for margin in margins)
            + r" \\",
            "".join(rf"\cmidrule(lr){{{3 + len(paths) * i}-{2 + len(paths) * (i + 1)}}}" for i in range(len(margins))),
            r"\head{Condition} & \head{Spread} & " + " & ".join(f"{n_paths} futures" for _ in margins for n_paths in paths)
            + r" \\ \midrule"]
    text = [
        r"\subsection{Study 3: a verdict with a margin}",
        r"\label{sec:results-margin}",
        "",
        r"Table~\ref{tab:margin} gives the counts behind the right panel of Figure~\ref{fig:measurement}. FAIL "
        f"meets the design, with {fail['low']} to {fail['high']} errors in {repetitions} repetitions and an "
        f"interval above 5\\% in {fail['above']} of {len(fourth['on_margin'])} settings. WITHIN\\_TOLERANCE does "
        f"not: {within['low']} to {within['high']} errors, and an interval above 5\\% in {within['above']} settings, "
        f"{within['above_inflated']} of them with a spread that is too wide. With the distance "
        f"{100 * (fourth['within_beyond_multiple'] - 1):.0f}\\% beyond the margin it was still returned in up to "
        f"{fourth['within_beyond']} repetitions. Our plan had expected it to keep its level.",
        "",
        _table(rf"\textbf{{Wrong verdicts with the truth exactly on the margin}}, as FAIL / WITHIN\_TOLERANCE, of "
               f"{repetitions} repetitions. The design allows about {0.05 * repetitions:.0f}.",
               "tab:margin", "@{}ll" + "r" * (len(margins) * len(paths)) + "@{}", head,
               body[:-1], size="footnotesize"),
        "",
        f"The estimator is not biased: over {fourth['cells']} settings its mean is within "
        f"{max(abs(value) for value in fourth['bias_z']):.1f} standard errors of the truth. The interval is the "
        "problem (a reading made after the run). Its standard error has the right size on average, but with a "
        "spread that is too wide it moves with the estimate (correlation "
        f"{min(reading['inflated']):.2f} to {max(reading['inflated']):.2f}), so a low estimate comes with a short "
        "interval and slips below the margin. At a distance of zero, where WITHIN\\_TOLERANCE is correct, it was "
        f"returned in {at_zero(margins[0], paths[0])} of {zero[margins[0], paths[0]]['n']:,} repetitions with "
        f"{paths[0]} futures and {at_zero(margins[0], paths[1])} with {paths[1]} at a margin of {margins[0]:g}, and "
        f"in {at_zero(margins[1], paths[0])} and {at_zero(margins[1], paths[1])} at {margins[1]:g}.",
    ]
    return "\n".join(text)


def predictability_section(fifth):
    rows, low, high = fifth["rows"], *fifth["noise"]

    def ratio(pattern, noise):
        found = rows[pattern, noise]["primary_ratio"]
        return f"{found['median']:.2f} [{found['p05']:.2f}, {found['p95']:.2f}]"

    def entropy(pattern, noise):
        return f"{rows[pattern, noise]['median_wpe']:.2f}"

    def median(pattern, noise):
        return f"{fifth['medians'][pattern, noise]:.2f}"

    body = [f"{PATTERN_LABELS[pattern]} & {ratio(pattern, low)} & {ratio(pattern, high)} & "
            f"{entropy(pattern, low)} & {entropy(pattern, high)} \\\\" for pattern in fifth["order"]]
    history = rows["level_shift", low]["history_ratio"]["median"]
    correlations = fifth["correlations"]
    text = [
        r"\subsection{Study 3: predictability estimates}",
        r"\label{sec:results-predictability}",
        "",
        r"Table~\ref{tab:predictability} gives the numbers behind Figure~\ref{fig:bound}. The plan expected the "
        "bound to be close on the eight stationary rows and off on the others. It was wrong about four of them: on "
        f"the seasonal rows ({median('seasonal', low)} and {median('seasonal', high)}) and the level-shift rows "
        f"({median('level_shift', low)} and {median('level_shift', high)}) the bound is close. As its paper defines "
        "it, the bound uses the future values that were realized; from the history alone, the ratio for the level "
        f"shift is {history:.1f} at low noise. Entropy is highest on the rows of pure noise and of a fixed level. "
        "Over the 20 rows its rank correlation with the exact unavoidable error is "
        f"{correlations['wpe_vs_floor']['rho']:.2f}, and {correlations['wpe_vs_scale_free_floor']['rho']:.2f} once "
        "that error is divided by the variance of the history.",
        "",
        _table(r"\textbf{Two estimates of predictability.} The spectral bound divided by the exact unavoidable error "
               f"(median and 5th to 95th percentile over {fifth['series'][0]} series; 1 is exact) and the median "
               "weighted permutation entropy (0 to 1).",
               "tab:predictability", "@{}lrrrr@{}",
               [r" & \multicolumn{2}{c}{\head{Bound / exact value}} & \multicolumn{2}{c}{\head{Entropy}} \\",
                r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
                r"\head{Kind of series} & Low noise & High noise & Low & High \\ \midrule"], body),
    ]
    return "\n".join(text)


def zoo_section(zoo):
    pretrained = zoo["pretrained"]

    def spread(group):
        values = pretrained["groups"][group]
        return f"{min(values):.0f} to {max(values):.0f}"

    cycles = " and ".join(f"{value:.0f}" for value in pretrained["groups"]["partly"])
    text = [
        r"\subsection{Study 3: nine models}",
        r"\label{sec:results-zoo}",
        "",
        r"Figure~\ref{fig:models} prints every score, and the records hold the interval of each. Before its run, "
        "the plan stated how each kind of series relates to the synthetic part of the data that Chronos was trained "
        "on, which comes from Gaussian processes with constant, white-noise, linear, RBF, rational-quadratic and "
        r"periodic kernels~\cite{ansari2024chronos}. Five kinds resemble it (pure noise, a fixed level, a trend, a "
        "seasonal cycle, and a trend with a cycle), irregular cycles do in part, and four are not in it (a level "
        f"shift, mean reversion and the two random walks). Chronos scores {spread('resembling')} on the first group, "
        f"{cycles} on irregular cycles and {spread('not_contained')} on the last. So the resemblance does not order "
        "its scores. What its real training data held cannot be stated.",
    ]
    return "\n".join(text)


def render_tex(summary):
    """The Study 3 part of the appendix with the full results."""
    check_study3_conclusions(summary)
    sections = [mutants_section(summary["part_1"]), learners_section(summary["part_2"]),
                suites_section(summary["part_3"]), margin_section(summary["part_4"]),
                predictability_section(summary["part_5"]), zoo_section(summary["zoo"])]
    return ("% Generated by experiments/render_study3.py from experiments/results-v3; do not edit by hand.\n\n"
            + "\n\n".join(sections) + "\n")


def macros_text(summary):
    """The macro definitions that experiments.render_supplement appends to generated-macros.tex."""
    return ("% Study 3 (protocol 3.0, experiments/results-v3), registered before its runs; do not edit.\n"
            + "".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in study3_macros(summary).items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--paper-dir", type=Path, default=ROOT / "paper")
    args = parser.parse_args()
    summary = summarize(load_study3(args.results_dir))
    fragment = args.paper_dir / "generated-study3.tex"
    fragment.write_text(render_tex(summary), encoding="utf-8")
    print(json.dumps({"results": str(fragment), "macros": len(study3_macros(summary))}))


if __name__ == "__main__":
    main()
