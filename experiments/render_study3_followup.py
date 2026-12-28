"""Check the records of protocol 3.1 and write their summary tables and the paper's appendix on them.

    python -m experiments.render_study3_followup
    python -m experiments.render_study3_followup --check

Reads experiments/results-v3-followup and the saved records of Study 3, and writes into
experiments/results-v3-followup/summary:

- ``scores.csv``: each model's score with its interval, per cell and history length;
- ``against-right-model.csv``: the same score at 120 steps beside the score of the right model on the same series,
  and how many times the right model's avoidable error the model makes;
- ``split.csv``: the points lost at 120 steps, divided into estimation error and the cost of the wrong model;
- ``attainable-marks.csv``: the package's attainable marks with their intervals;
- ``training-seeds.csv``: the scores of the networks over their training seeds;
- ``bugs-caught.csv``: the planted bugs caught by each check, beside the learners of Study 3;
- ``summary.json``: the controls, and what became of each expectation of the plan.

The tables hold one row per point of a plot. The appendix goes to paper/generated-followup.tex;
``experiments.render_supplement`` adds ``macros_text`` to paper/generated-macros.tex.

``--check`` writes nothing and fails when a stored file differs from the records by more than rounding (the last
digits of a sum depend on the platform).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
import re

import numpy as np

from . import error_split, followup_common as followup, study3_common as common
from .common import sha256
from .run_followup_errors import MODELS, NETWORKS, PRETRAINED, history_lengths, series_seeds, training_repeats

SHORT = 120
KINDS = ("cosmic_ray", "catalogue", "study2")
CHECKS = ("output", "scalar_shift", "target_shift", "calibrated_shift", "loss", "answer_key", "paired")
SHOWN = ("ridge_quick_start", "trained_network", "hgb_lags", "auto_arima", "ets", "theta", "chronos_small",
         "context_parroting", "seasonal_naive", "last_value")  # the ten models of the paper's figures
MODEL_NAMES = dict(zip(SHOWN, ("Ridge on lags", "Trained network on lags", "Gradient boosting on lags", "AutoARIMA",
                               "ETS", "Theta", "Chronos", "Context parroting", "Seasonal naive", "Last value")))
NOTHING_ESTIMATED = ("last_value", "seasonal_naive")
SAME_PROBLEM = ("noise", "level")  # one problem for a network that standardizes its own window
RELATIVE = 1e-6
NUMBER = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?(?:e[-+]?\d+)?)(?![\w.])")


def require(condition, message):
    if not condition:
        raise ValueError(f"The records of protocol 3.1 do not hold: {message}")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# Records -------------------------------------------------------------------------------------------------------------

def load_errors(folder, protocol):
    """{model: {(pattern, noise_sd, history_length): cell}} after checking every record against its manifest."""
    models, commits = {}, set()
    for model in MODELS:
        path = Path(folder) / f"{model}.json"
        record, manifest = _read(path), _read(path.with_name(f"{model}.manifest.json"))
        require(record["model"] == manifest["model"] == model, f"{path.name} belongs to {model}")
        require(manifest["record_sha256"] == sha256(path), f"{path.name} is the file its manifest describes")
        commits.add(manifest["plan_commit"])
        cells = {(cell["pattern"], cell["noise_sd"], cell["history_length"]): cell for cell in record["cells"]}
        lengths = history_lengths(protocol, model)
        require(len(cells) == len(record["cells"]) == 20 * len(lengths), f"{model} has 20 cells a history length")
        for (pattern, _, length), cell in cells.items():
            seeds = series_seeds(protocol, model, length)
            require(cell["seeds"] == seeds and len(cell["avoidable"]) == len(cell["unavoidable"]) == len(seeds),
                    f"{model} ran the registered series of {pattern} at {length} steps")
            require(cell["fits"] == len(seeds) * training_repeats(protocol, model, length),
                    f"{model} made the registered number of fits on {pattern} at {length} steps")
        models[model] = cells
    require(len(commits) == 1, "every model ran from one commit of the plan")
    return models, commits.pop()


def reproduces_study3(models, folder):
    """The largest relative difference from the errors that Study 3 saved for the same 30 series, per model."""
    out = {}
    for model, cells in models.items():
        path = Path(folder) / f"{model}.json"
        if model in NETWORKS + PRETRAINED or not path.is_file():
            continue
        worst = 0.0
        for saved in _read(path)["cells"]:
            again = np.array(cells[saved["pattern"], saved["noise_sd"], SHORT]["avoidable"][:len(saved["avoidable"])])
            saved = np.array(saved["avoidable"])
            worst = max(worst, float(np.max(np.abs(again - saved) / np.maximum(np.abs(saved), 1e-300))))
        out[model] = worst
    return out


def sampled_again(models, folder):
    """The largest difference, in points, between a pretrained model's scores then and now on the series of Study 3.

    These models draw random samples, with other seeds than in Study 3."""
    out = {}
    for model in PRETRAINED:
        gaps = []
        for saved in _read(Path(folder) / f"{model}.json")["cells"]:
            cell, count = models[model][saved["pattern"], saved["noise_sd"], SHORT], len(saved["avoidable"])
            unavoidable = np.mean(cell["unavoidable"][:count])
            then, now = (100 * unavoidable / (unavoidable + np.mean(errors[:count]))
                         for errors in (saved["avoidable"], cell["avoidable"]))
            gaps.append(abs(then - now))
        out[model] = float(max(gaps))
    return out


# Tables --------------------------------------------------------------------------------------------------------------

def score_rows(models):
    rows = []
    for model, cells in models.items():
        for (pattern, noise, length), cell in cells.items():
            found = error_split.score_with_interval(cell["unavoidable"], cell["avoidable"])
            rows.append({"model": model, "pattern": pattern, "noise_sd": noise, "history_length": length,
                         "series": found["series"], "score": found["score"], "score_low": found["low"],
                         "score_high": found["high"]})
    return rows


def right_model_rows(models):
    rows = []
    for model, cells in models.items():
        if model == "attainable_mark":
            continue
        for (pattern, noise, length), cell in cells.items():
            if length != SHORT:
                continue
            right = models["right_model"][pattern, noise, SHORT]
            score = error_split.score_with_interval(cell["unavoidable"], cell["avoidable"])
            mark = error_split.score_with_interval(right["unavoidable"], right["avoidable"])
            ratio = error_split.compare_with_right_model(cell["unavoidable"], cell["avoidable"], right["avoidable"])
            rows.append({"model": model, "pattern": pattern, "noise_sd": noise, "series": score["series"],
                         "score": score["score"], "score_low": score["low"], "score_high": score["high"],
                         "right_model": mark["score"], "right_model_low": mark["low"],
                         "right_model_high": mark["high"], "points": ratio["points"], "ratio": ratio["ratio"],
                         "ratio_low": ratio["low"], "ratio_high": ratio["high"], "verdict": ratio["verdict"]})
    return rows


def longest(protocol, model):
    return max(history_lengths(protocol, model))


def split_rows(models, protocol):
    rows = []
    for model, cells in models.items():
        long_length = longest(protocol, model)
        if long_length == SHORT:
            continue
        for (pattern, noise, length), cell in cells.items():
            if length != SHORT:
                continue
            found = error_split.split(cell["unavoidable"], cell["avoidable"],
                                      cells[pattern, noise, long_length]["avoidable"])
            row = {"model": model, "pattern": pattern, "noise_sd": noise, "long_history": long_length,
                   "series": found["series"], "long_series": found["long_series"]}
            for part in ("lost", "wrong_model", "estimation"):
                row.update({part: found[part]["points"], f"{part}_low": found[part]["low"],
                            f"{part}_high": found[part]["high"]})
            rows.append({**row, "wrong_model_share": found["wrong_model_share"]})
    return rows


def mark_rows(models):
    from timegym.scorecard import _ATTAINABLE

    rows = []
    for (pattern, noise, _), cell in models["attainable_mark"].items():
        found = error_split.score_with_interval(cell["unavoidable"], cell["avoidable"])
        rows.append({"pattern": pattern, "noise_sd": noise, "series": found["series"],
                     "printed_mark": _ATTAINABLE[pattern][noise], "mark": found["score"],
                     "mark_low": found["low"], "mark_high": found["high"]})
    return rows


def seed_rows(models):
    """Per network and cell: the score of every training seed, and the part of the error that the seed makes."""
    rows = []
    for model in NETWORKS:
        for (pattern, noise, length), cell in models[model].items():
            if "by_training_seed" not in cell:
                continue
            u = float(np.mean(cell["unavoidable"]))
            by_seed = np.mean(np.array(cell["by_training_seed"]), axis=0)
            scores = 100 * u / (u + by_seed)
            rows.append({"model": model, "pattern": pattern, "noise_sd": noise, "history_length": length,
                         "series": len(cell["seeds"]), "training_seeds": len(scores), "first_seed": scores[0],
                         "lowest": scores.min(), "median": float(np.median(scores)), "highest": scores.max(),
                         "seed_share_of_error": float(np.mean(cell["seed_spread"]) / by_seed.mean())})
    return rows


# Planted bugs --------------------------------------------------------------------------------------------------------

def _stages(funnel_rows):
    return {(row["learner"], row["kind"], row["stage"]): int(row["count"]) for row in funnel_rows if row["count"]}


def _table(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def bug_rows(network, study3):
    """Bugs caught in at least one of six conditions, by learner, kind of bug and check."""
    tables = {("Study 3", None): _stages(_table(Path(study3) / "funnel.csv"))}
    for arm in ("matched_seed", "different_seeds", "calibrated_shift"):
        tables["network", arm] = _stages(_table(Path(network) / f"{arm}-funnel.csv"))
    rows = []
    for (record, arm), stages in tables.items():
        for learner in dict.fromkeys(name for name, _, _ in stages):
            for kind in KINDS:
                for check in CHECKS:
                    if (learner, kind, f"caught_{check}") in stages:
                        rows.append({"record": record, "arm": arm or "", "learner": learner, "kind": kind,
                                     "check": check, "caught": stages[learner, kind, f"caught_{check}"],
                                     "bugs": stages[learner, kind, "not_equivalent"]})
    return rows


def caught(rows, check, kind, *, learner=None, arm=None):
    found = [row for row in rows if row["check"] == check and row["kind"] == kind
             and (learner is None or row["learner"] == learner) and (arm is None or row["arm"] == arm)]
    require(len(found) == 1, f"one count for {check}, {kind}, {learner or arm}")
    return found[0]["caught"]


# What the plan expected ----------------------------------------------------------------------------------------------

def expectations(models, network, rows, bugs):
    """One entry per expectation of the plan, in its order: the numbers, and whether it held."""
    out = []

    def entry(held, **numbers):
        out.append({"held": bool(held), **numbers})

    fits = sum(cell["fits"] for cell in models["trained_network"].values())
    stopped = sum(cell["stopped_at_limit"] for cell in models["trained_network"].values())
    clean = [row for row in network["warnings"] if row["subject"] == "clean"]
    warned = sum(int(row["records_with_warnings"]) for row in clean)
    entry(stopped < fits / 1000 and warned == 0, fits=fits, stopped_at_limit=stopped,
          clean_cases_of_the_planted_bugs=sum(int(row["records"]) for row in clean), clean_cases_with_a_warning=warned)

    shift = network["results"]["shift_classification"]
    matched, free = shift["network_matched_seed"], shift["network_free_seed"]
    entry(matched["class"] == "exact" and free["class"] == "in distribution",
          matched_seed={key: matched.get(key) for key in ("class", "public_pass", "public_cases")},
          free_seed={key: free.get(key) for key in ("class", "public_pass", "public_cases", "calibrated_fails",
                                                    "calibrated_cases")})

    def shift_counts(**which):
        return {check: {kind: caught(bugs, check, kind, **which) for kind in KINDS[:2]}
                for check in ("scalar_shift", "target_shift")}

    if matched["class"] == "exact":
        mine, boosting = shift_counts(arm="matched_seed"), shift_counts(learner="hgb")
        entry(all(abs(mine[check]["cosmic_ray"] - 6) <= 1 and mine[check]["catalogue"] <= 2 for check in mine),
              network=mine, boosting=boosting)
    else:
        entry(False, note="the exact shift checks do not apply")

    pairs = {"trained_network": {kind: caught(bugs, "paired", kind, arm="matched_seed") for kind in KINDS},
             "other_seeds": {kind: caught(bugs, "paired", kind, arm="different_seeds") for kind in KINDS},
             "perceptron_500": {kind: caught(bugs, "paired", kind, learner="mlp_window_standardized")
                                for kind in KINDS}}
    entry(all(pairs["trained_network"][kind] >= pairs[other][kind] for kind in KINDS
              for other in ("other_seeds", "perceptron_500")), paired=pairs)
    entry(pairs["trained_network"]["cosmic_ray"] < 12, generated_bugs_caught=pairs["trained_network"]["cosmic_ray"])

    same = {model: [row["score"] for row in rows["scores"] if row["model"] == model
                    and row["pattern"] in SAME_PROBLEM and row["history_length"] == SHORT] for model in NETWORKS}
    spread = {model: max(values) - min(values) for model, values in same.items()}
    seeds = [row for row in rows["seeds"] if row["model"] == "perceptron_500" and row["pattern"] in SAME_PROBLEM]
    entry(max(spread.values()) < 0.5, scores=same, largest_difference=spread,
          perceptron_over_training_seeds=[min(row["lowest"] for row in seeds), max(row["highest"] for row in seeds)])

    def shares(model, patterns):
        return [row["wrong_model_share"] for row in rows["split"]
                if row["model"] == model and row["pattern"] in patterns]

    every = {row["pattern"] for row in rows["split"]}
    ridge = shares("ridge_quick_start", ("noise",))
    fixed = {model: sorted(shares(model, every)) for model in NOTHING_ESTIMATED}
    entry(max(ridge) <= 0.2 and all(np.median(values) >= 0.9 for values in fixed.values()),
          ridge_on_noise_wrong_model_share=ridge,
          median_wrong_model_share={model: float(np.median(values)) for model, values in fixed.items()},
          lowest_wrong_model_share={model: values[0] for model, values in fixed.items()})
    return out


def controls(models, rows, saved, sampled):
    marks = rows["marks"]
    right = [row for row in rows["split"] if row["model"] == "right_model"]
    return {
        "largest_relative_difference_from_study3": saved,
        "largest_score_difference_from_study3_with_other_samples": sampled,
        "largest_difference_from_the_printed_marks": max(abs(row["mark"] - row["printed_mark"]) for row in marks),
        "right_model_wrong_model_points": [min(row["wrong_model"] for row in right),
                                           max(row["wrong_model"] for row in right)],
        "verdicts_at_120_steps": {
            model: {verdict: sum(row["verdict"] == verdict for row in rows["against"] if row["model"] == model)
                    for verdict in ("worse", "level", "better")}
            for model in models if model not in ("right_model", "attainable_mark")},
        "stopped_at_limit": {model: [sum(cell["stopped_at_limit"] for cell in models[model].values()),
                                     sum(cell["fits"] for cell in models[model].values())] for model in NETWORKS}}


# Paper ---------------------------------------------------------------------------------------------------------------

def reading(data):
    """The numbers that the paper takes from the records, by name."""
    low = {(row["model"], row["pattern"]): row for row in data["against"] if row["noise_sd"] == 0.5}
    parts = {(row["model"], row["pattern"]): row for row in data["split"] if row["noise_sd"] == 0.5}
    compared = [row for row in data["against"] if row["model"] in SHOWN]
    require(len(compared) == 20 * len(SHOWN), "ten models have 20 cells each")
    bugs = {(row["arm"] or row["learner"], row["kind"], row["check"]): row["caught"] for row in data["bugs"]}
    seeds = {model: [row for row in data["seeds"] if row["model"] == model] for model in NETWORKS}
    noise = [row for row in seeds["perceptron_500"] if row["pattern"] in SAME_PROBLEM]
    return {
        "low": low, "parts": parts, "bugs": bugs, "seeds": seeds, "noise_seeds": noise,
        "level": [(row["model"], row["pattern"], row["noise_sd"]) for row in compared if row["verdict"] == "level"],
        "better": [(row["model"], row["pattern"], row["noise_sd"]) for row in compared if row["verdict"] == "better"],
        "compared": compared,
        "causes": {model: [row["wrong_model_share"] for row in data["split"] if row["model"] == model]
                   for model in SHOWN},
        "controls": data["summary"]["controls"], "expectations": data["summary"]["expectations"],
        "shift": data["network"]["results"]["shift_classification"],
        "matched": data["network"]["results"]["matched_seed"],
        "different": data["network"]["results"]["different_seeds"], "clean": data["network"]["clean"],
        "chronos_long_trend": next(row["score"] for row in data["scores"] if (row["model"], row["pattern"]) == (
            "chronos_small", "trend") and row["noise_sd"] == 0.5 and row["history_length"] == 480),
        "calibrated_percent": _flagged_percent(data["network"]["results"]["calibrated_shift"], "calibrated_shift")}


def _flagged_percent(arm, check):
    """The share of the cases with a bug that a check flagged, over every bug and condition of one arm."""
    counts = [condition["statistical"][check] for source in arm["sources"]
              for condition in source.get("conditions", {}).values()]
    return 100 * sum(row["alarms"] for row in counts) / sum(row["cases"] for row in counts)


def followup_macros(data):
    """Macro name to value for every number that the hand-written prose takes from these records."""
    found = reading(data)
    bugs = found["bugs"]

    def score(model, pattern):
        return f"{found['low'][model, pattern]['score']:.0f}"

    def lost(model, pattern, part="lost"):
        return f"{found['parts'][model, pattern][part]:.0f}"

    return {
        "FollowSeries": min(row["series"] for row in found["compared"]), "FollowScores": len(found["compared"]),
        "FollowAsGood": len(found["level"]) + len(found["better"]),
        "FollowPairedCaught": bugs["matched_seed", "cosmic_ray", "paired"],
        "FollowCataloguePairedCaught": bugs["matched_seed", "catalogue", "paired"],
        "FollowOtherSeedsCaught": bugs["different_seeds", "cosmic_ray", "paired"],
        "FollowOtherSeedsCatalogueCaught": bugs["different_seeds", "catalogue", "paired"],
        "FollowShiftCaught": bugs["matched_seed", "cosmic_ray", "scalar_shift"],
        "FollowBoostingShiftCaught": bugs["hgb", "cosmic_ray", "scalar_shift"],
        "FollowCalibratedMutantPercent": f"{found['calibrated_percent']:.1f}",
        "FollowRidgeWalkLost": lost("ridge_quick_start", "random_walk"),
        "FollowRidgeWalkWrong": lost("ridge_quick_start", "random_walk", "wrong_model"),
        "FollowNaiveWalkLost": lost("seasonal_naive", "random_walk"),
        "FollowBoostingTrendLost": lost("hgb_lags", "trend"),
        "FollowEtsCyclesLost": lost("ets", "cycles"), "FollowEtsSeasonLost": lost("ets", "seasonal"),
        "FollowBoostingShift": score("hgb_lags", "level_shift"), "FollowThetaShift": score("theta", "level_shift"),
        "FollowLastWalk": score("last_value", "random_walk"),
        "FollowChronosNoise": score("chronos_small", "noise"), "FollowChronosTrend": score("chronos_small", "trend"),
        "FollowChronosLongTrend": f"{found['chronos_long_trend']:.0f}",
    }


def macros_text(data):
    return ("% Follow-up to Study 3 (protocol 3.1, experiments/results-v3-followup); do not edit.\n"
            + "".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in followup_macros(data).items()))


def network_section(found):
    """Appendix: the planted bugs with the network that finishes training."""
    from .render_study3 import CHECK_LABELS, _table

    bugs, shift, controls = found["bugs"], found["shift"], found["controls"]
    matched, free = shift["network_matched_seed"], shift["network_free_seed"]
    columns = (("hgb", "Boosting"), ("mlp_window_standardized", "Network, cut short"),
               ("matched_seed", "Trained, one seed"), ("different_seeds", "Trained, other seeds"))

    def entry(arm, check):
        if check == "calibrated_shift" and arm == "different_seeds":
            arm = "calibrated_shift"
        values = [bugs.get((arm, kind, check)) for kind in KINDS]
        return "---" if None in values else " / ".join(map(str, values))

    checks = ("output", "scalar_shift", "target_shift", "calibrated_shift", "loss", "answer_key", "paired")
    body = [f"{CHECK_LABELS[check]} & " + " & ".join(entry(arm, check) for arm, _ in columns) + r" \\"
            for check in checks]
    clean = {name: _clean_alarms(found["matched"], name) for name in ("loss", "answer_key")}
    require([item["held"] for item in found["expectations"]] == [True, True, False, False, True, True, True],
            "the plan was wrong about the shift check's count and about matched seeds, and right about the rest")
    borderline = _borderline_copies(found["matched"], found["different"])
    exact = {check: [int(row["count"]) for row in found["clean"] if row["check"] == check]
             for check in ("output", "scalar_shift", "target_shift")}
    cases = sum(int(row["cases"]) for row in found["clean"] if row["check"] == "target_shift")
    require(sum(exact["output"]) == sum(exact["scalar_shift"]) == 0 and sum(exact["target_shift"]) == 1,
            "only the per-series shift check fires on a clean case, once")
    stopped, fits = controls["stopped_at_limit"]["trained_network"]
    return "\n".join([
        r"\subsection{Follow-up: a network that finishes training}",
        r"\label{sec:results-network}",
        "",
        f"The trained network stopped by itself in {'all' if not stopped else fits - stopped} {fits:,} fits of the "
        "scorecard and on every clean case of the planted bugs. With one training seed a case, the shift check passes "
        f"on {matched['public_pass']} of {matched['public_cases']} clean cases; with a new seed at every fit, on "
        f"{free['public_pass']}, and the calibrated check fails on {free['calibrated_fails']} of "
        f"{free['calibrated_cases']}. Table~\\ref{{tab:trained}} counts the bugs caught. On its clean evaluation cases "
        f"the error alarm fired on {clean['loss']} and the answer-key alarm on {clean['answer_key']}. The check that "
        f"shifts each series by its own amount fired once in {cases:,} clean cases, with a miss of 0.0002: the "
        "optimizer can turn a rounding error into a slightly different network. Its counts leave that condition out, "
        "as the plan asks. With other seeds the two alarms catch "
        f"{borderline} more generated bugs. They all make the same change to the pipeline, and its count of alarms in "
        "one condition lies on one side of the threshold or the other, so read that difference as one event.",
        "",
        "Five of the plan's seven expectations held. We had expected the shift check to catch as many bugs here as "
        "with boosting, and matched seeds to help the paired check. Neither did.",
        "",
        _table(r"\textbf{Bugs caught with a network that finishes training}, as generated / catalogue / Study 2 bugs, "
               "of 12 / 12 / 3. The first two columns are those of Table~\\ref{tab:learners}. In the last column the "
               "faulty pipeline is trained with other seeds than the clean one; its calibrated shift check used 16 "
               "series per condition instead of 93.",
               "tab:trained", "@{}lcccc@{}",
               [r"\head{Check} & " + " & ".join(rf"\head{{{label}}}" for _, label in columns) + r" \\ \midrule"],
               body, size="footnotesize"),
    ])


def _borderline_copies(matched, different):
    """How many more generated bugs each alarm catches with other seeds, after checking that they are one change."""
    def by_source(arm, alarm):
        return {source["id"]: (any(row["decisions"][alarm]["cosmic_ray"]["holm"]
                                   for row in source["conditions"].values() if row["decisions"].get(alarm)),
                               [row["statistical"][alarm]["alarms"] for row in source["conditions"].values()])
                for source in arm["sources"]
                if any(label["kind"] == "cosmic_ray" for label in source["labels"]) and "conditions" in source}

    extra, counts = set(), set()
    for alarm in ("loss", "answer_key"):
        one, other = by_source(matched, alarm), by_source(different, alarm)
        require(set(one) == set(other), "both arms ran the same generated bugs")
        found = {source for source in one if other[source][0] and not one[source][0]}
        require(not any(one[source][0] and not other[source][0] for source in one),
                f"the {alarm} alarm catches no generated bug with one seed only")
        extra.add(frozenset(found))
        counts.add(len({(tuple(one[source][1]), tuple(other[source][1])) for source in found}))
    require(len(extra) == 1 and counts == {1}, "the extra bugs are the same for both alarms and forecast alike")
    return len(extra.pop())


def _clean_alarms(learner, alarm):
    found = learner["curves"][alarm]["false_alarm"]["intervals"]["12"]
    return f"{found['count']} of {found['n']}"


def causes_section(found):
    """Appendix: every score, and the split counted over the 20 cells."""
    from .render_study3 import _table

    controls, noise = found["controls"], found["noise_seeds"]
    body = []

    def seed_share(model):
        share = 100 * np.median([row["seed_share_of_error"] for row in found["seeds"][model]])
        return f"{share:.0f}\\%" if share >= 1 else r"less than 1\%"

    for model in SHOWN:
        rows = [row for row in found["compared"] if row["model"] == model]
        shares, losses = found["causes"][model], sorted(100 - row["score"] for row in rows)
        good = sum(row["verdict"] != "worse" for row in rows)
        body.append(f"{MODEL_NAMES[model]} & {good} & {losses[0]:.0f} & {np.median(losses):.0f} & "
                    f"{losses[-1]:.0f} & {sum(share < 0.5 for share in shares)} & "
                    f"{sum(share >= 0.5 for share in shares)} \\\\")
    low, high = controls["right_model_wrong_model_points"]
    return "\n".join([
        r"\subsection{Follow-up: ranges and causes}",
        r"\label{sec:results-causes}",
        "",
        r"Figure~\ref{fig:models} prints every score. The first 30 series of each cell gave the errors that Study 3 "
        "had saved, digit for digit; only Chronos, which draws new random samples, differs, by at most "
        f"{controls['largest_score_difference_from_study3_with_other_samples']['chronos_small']:.1f} points. The right "
        "model behaves as it should: on a long history it loses "
        f"{low:.1f} to {high:.1f} points. Table~\\ref{{tab:causes}} counts the causes over the 20 cells.",
        "",
        _table(r"\textbf{Where ten models lose their points}, over the 20 cells of the scorecard: cells as good as the "
               "right model, the smallest, median and largest loss, and the cells in which more than half of the loss "
               "is estimation error or the wrong model.",
               "tab:causes", "@{}lrrrrrr@{}",
               [r" & & \multicolumn{3}{c}{\head{Points lost}} & \multicolumn{2}{c}{\head{Mostly}} \\",
                r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
                r"\head{Model} & \head{As good} & Least & Median & Most & Estimation & Wrong model \\ \midrule"], body),
        "",
        "One caution about the split. On pure noise the trained network still loses points after 1,920 steps, although "
        "a constant is easy for it to express. Its weight penalty is divided by the length of the history, so a longer "
        "one also lets the weights grow, and it goes on fitting noise. More data does not repair this way of training; "
        "that is what the split says, and not that a network could not learn the rule.",
        "",
        "The training seed decides little once training is finished: over 20 seeds it makes "
        f"{seed_share('trained_network')} of the network's avoidable error in the median cell, against "
        f"{seed_share('perceptron_500')} for the perceptron that stops at 500 iterations. Pure noise and a fixed "
        "level are one problem for a network that scales its own lags, yet Study 3 had printed 37, 54, 66 and 23 for "
        "that perceptron on those four cells. With one set of seeds it gets the same "
        f"{noise[0]['first_seed']:.0f} on all four, and between {min(row['lowest'] for row in noise):.0f} and "
        f"{max(row['highest'] for row in noise):.0f} depending on the seed.",
    ])


def render_tex(data):
    found = reading(data)
    return ("% Generated by experiments/render_study3_followup.py from experiments/results-v3-followup; do not edit by "
            "hand.\n\n" + "\n\n".join([network_section(found), causes_section(found)]) + "\n")


# Files ---------------------------------------------------------------------------------------------------------------

def same_text(first, second, tolerance=1e-4):
    """Whether two files hold the same words and, up to rounding, the same numbers."""
    first, second = (NUMBER.split(text) for text in (first, second))
    return first[::2] == second[::2] and len(first) == len(second) and all(
        a == b or math.isclose(float(a), float(b), rel_tol=tolerance, abs_tol=1e-9)
        for a, b in zip(first[1::2], second[1::2]))


def _number(value):
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.6g}" if math.isfinite(value) else str(float(value))
    return "" if value is None else str(value)


def csv_text(rows):
    handle = io.StringIO()
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows({key: _number(value) for key, value in row.items()} for row in rows)
    return handle.getvalue()


def _rounded(value):
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(item) for item in value]
    return float(f"{float(value):.6g}") if isinstance(value, (float, np.floating)) else value


def load_network(folder, plan_commit):
    folder = Path(folder)
    manifest = _read(folder / "manifest.json")
    require(manifest["plan_commit"] == plan_commit, "both parts ran from one commit of the plan")
    return {"results": _read(folder / "results.json"), "warnings": _table(folder / "warnings.csv"),
            "clean": _table(folder / "matched_seed-clean.csv")}


def collect(results=followup.RESULTS):
    """Every table, control and answered expectation, from the checked records."""
    results, protocol = Path(results), followup.load_protocol()
    models, plan_commit = load_errors(results / "errors", protocol)
    saved = reproduces_study3(models, common.RESULTS / "zoo")
    require(saved and max(saved.values()) <= RELATIVE,
            f"the first 30 series give the errors that Study 3 saved, within {RELATIVE:g}: {saved}")
    sampled = sampled_again(models, common.RESULTS / "zoo")
    network = load_network(results / "network", plan_commit)
    rows = {"scores": score_rows(models), "against": right_model_rows(models), "split": split_rows(models, protocol),
            "marks": mark_rows(models), "seeds": seed_rows(models),
            "bugs": bug_rows(results / "network", common.RESULTS / "part-2")}
    answers = expectations(models, network, rows, rows["bugs"])
    return {**rows, "network": network, "summary": {
        "plan_commit": plan_commit, "controls": controls(models, rows, saved, sampled),
        "expectations": [{"expected": text, **found}
                         for text, found in zip(protocol["expectations"], answers, strict=True)]}}


TABLES = {"scores.csv": "scores", "against-right-model.csv": "against", "split.csv": "split",
          "attainable-marks.csv": "marks", "training-seeds.csv": "seeds", "bugs-caught.csv": "bugs"}


def summary_files(data):
    """{file name: text} of every summary file."""
    return {**{name: csv_text(data[key]) for name, key in TABLES.items()},
            "summary.json": json.dumps(_rounded(data["summary"]), indent=2, allow_nan=False) + "\n"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=followup.RESULTS)
    parser.add_argument("--paper-dir", type=Path, default=common.ROOT / "paper")
    parser.add_argument("--check", action="store_true", help="Compare the stored summary with the records")
    args = parser.parse_args(argv)
    data = collect(args.results)
    files = {args.results / "summary" / name: text for name, text in summary_files(data).items()}
    files[args.paper_dir / "generated-followup.tex"] = render_tex(data)
    if args.check:
        stale = [path.name for path, text in files.items()
                 if not path.is_file() or not same_text(path.read_text(encoding="utf-8"), text)]
        if stale:
            raise SystemExit("Out of date, run python -m experiments.render_study3_followup: " + ", ".join(stale))
        return
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(f"Wrote {len(files)} files")


if __name__ == "__main__":
    main()
