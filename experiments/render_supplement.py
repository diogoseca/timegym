"""Render recorded supplement results; never rerun or modify the protocol.

    python -m experiments.render_supplement

Writes paper/generated-supplement.tex and paper/generated-macros.tex. Numerical
results and their protocol are checked against the recorded manifest first.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import (answer_key_error, close_statistics, require_conclusion, scientific_tex, sha256)


ROOT = Path(__file__).resolve().parents[1]
CHECKS = ("contract", "scalar_shift", "target_shift", "conformance", "loss")
CONDITION_LABELS = {
    "white_noise_locations": "White noise",
    "ar1_positive": "Positive AR(1)",
    "ar1_negative": "Negative AR(1)",
    "opposing_trends": "Opposing trends",
    "seasonal_scales": "Seasonal cycles",
    "random_walk_drifts": "Random walk with drift",
    "factorized_white_noise": "White noise: independent targets",
    "correlated_white_noise": "White noise: correlated targets",
    "negative_ar1": "Negative AR(1)",
    "correlated_random_walk": "Correlated random walk with drift",
}
SHORT_FAULTS = {"reverse_prediction_lags": "Lags read backwards", "stale_recursive_state": "Loop reuses old inputs",
                "omit_inverse_target_scaling": "Scaling never undone",
                "swap_recursive_targets": "Two series swapped"}


def validate_recorded_results(results_path, results, manifest):
    digest = sha256(results_path)
    if manifest["results_sha256"] != digest:
        raise ValueError("Recorded results do not match their manifest fingerprint")
    if results["protocol_sha256"] != manifest["protocol_sha256"]:
        raise ValueError("Recorded protocol fingerprints disagree")
    if results["protocol_version"] != "2.0" or manifest["protocol"]["protocol_version"] != "2.0":
        raise ValueError("Expected supplement protocol 2.0")


def branch_counts(results, protocol):
    branches = ["clean", *protocol["model_study"]["faults"]]
    rows = []
    for branch in branches:
        records = [row for row in results["model"]["records"] if row["branch"] == branch]
        rows.append({"branch": branch, "n": len(records),
                     "counts": [sum(row["alarms"][check] for row in records) for check in CHECKS]})
    return rows


def render_tex(results, manifest, followup=None):
    """Study 2 text and tables; ``followup`` adds the exploratory answer-key alarm (protocol 2.1)."""
    protocol = manifest["protocol"]
    model, covariance = protocol["model_study"], protocol["covariance_study"]
    losses = results["model"]["loss_summaries"]
    improved = sum(row["clean_minus_faulty_mse"]["mean"] < 0 for row in losses)
    intervals_below_zero = sum(row["clean_minus_faulty_mse"]["ci95"][1] < 0 for row in losses)
    loss_comparisons = [row for row in results["model"]["condition_summaries"] if row["check"] == "loss"]
    loss_gained = sum(row["paired_alarm_gain"] for row in loss_comparisons)
    loss_lost = sum(row["paired_alarm_loss"] for row in loss_comparisons)
    counterexamples = [row for row in losses if row["clean_minus_faulty_mse"]["ci95"][0] > 0]
    require_conclusion([(row["condition"], row["fault"]) for row in counterexamples]
                       == [("random_walk_drifts", "stale_recursive_state")],
                       "one repair makes the realized error reliably larger, the loop on random walks with drift")
    repair = counterexamples[0]
    max_crps = max(abs(row["score_delta_from_clean"]["crps"]) for row in results["covariance"]["records"]
                   if row["variant"] == "partial_shuffle")
    suites = {row["variant"]: row for row in results["covariance"]["suite_summaries"]}
    require_conclusion(all(not row["alarms"]["contract"] for row in results["model"]["records"]),
                       "all retained implementation branches preserve the output contract")
    require_conclusion(suites["clean"]["holm_any_false_alarm"]["rate"] < suites["clean"]["raw_any_false_alarm"]["rate"],
                       "Holm reduces clean suite false alarms")
    require_conclusion(suites["reduced_spread"]["holm_any_alarm"]["rate"] < suites["reduced_spread"]["raw_any_alarm"]["rate"],
                       "Holm reduces detection in reduced-spread suites")
    require_conclusion(max_crps < 1e-12, "partial permutations preserve marginal CRPS up to roundoff")
    require_conclusion(all(row["null_hypotheses"] == {"clean": 4, "partial_shuffle": 1, "reduced_spread": 0}[row["variant"]]
                           for row in suites.values()), "declared suite null counts match the table caption")

    raised = repair["clean_minus_faulty_mse"]
    require_conclusion(raised["ci95"][0] > 0, "fixing the reused input raises the error on random walks with drift")

    lines = [
        "% Generated from experiments/results-v2; do not edit numerical statements manually.",
        r"\subsection{Study 2: four bugs in six conditions}",
        "Table~\\ref{tab:supplement-complete} breaks the lower half of Figure~\\ref{fig:matrix} down by condition. "
        f"The correct code had the lower mean squared error in {improved} of the {len(losses)} pairs of a bug and a "
        f"condition, and in {intervals_below_zero} the paired 95\\% interval lies wholly on that side. The "
        "exception discussed in the text is the reused input on random walks with drift, where fixing the bug "
        f"raised the error by {raised['mean']:.4f} (paired 95\\% interval {raised['ci95'][0]:.4f} to "
        f"{raised['ci95'][1]:.4f}) and improved "
        f"{repair['cases_improved_by_repair']} of {repair['n']} forecasts. Compared case by case with the correct "
        f"code, a bug turned the error alarm on {loss_gained} times and off {loss_lost} times.",
    ]
    key_cells = None
    if followup is not None:
        from .render_followup import answer_key_cells, check_followup_conclusions
        check_followup_conclusions(followup)
        key_cells = answer_key_cells(followup)
        expected = {(condition["id"], branch) for condition in model["conditions"] for branch in ["clean", *model["faults"]]}
        require_conclusion(set(key_cells) == expected, "the follow-up covers every Study 2 condition and branch")
        for (condition, branch), row in {(row["condition"], row["branch"]): row
                                         for row in followup["answer_key_alarm"]["rows"]}.items():
            frozen = sum(record["alarms"]["loss"] for record in results["model"]["records"]
                         if record["condition"] == condition and record["branch"] == branch)
            require_conclusion(row["loss_alarms"] == frozen, "the follow-up quotes the frozen loss alarms")
        lines.append(
            "The two exploratory checks compare distances from the answer key. The answer-key alarm is best on the "
            "two autoregressive conditions, where future noise hides reversed lags and reused inputs from the error "
            r"alarm. The paired check flagged \PairedFlagged{} of the \PairedPairs{} pairs as further from the key "
            "than the correct code. The three it did not flag are reversed lags on white noise and on opposing "
            "trends, which hardly change the distance, and the reused input on random walks with drift, which "
            "shortens it.")
    columns = " & ".join(rf"\head{{{name}}}" for name in ("Output", "Shift all", "Shift each", "Second", "Error", "Key")[
        :len(CHECKS) + bool(key_cells)])
    lines.extend([
        r"\begin{table}[p]\centering\footnotesize\renewcommand{\arraystretch}{1.0}",
        f"\\caption{{\\textbf{{Study 2 by condition.}} Cases flagged, of {model['evaluation_cases']}, by the output "
        "checks, the shift of all series, the shift of each series, the second implementation, the error alarm"
        + (" and the exploratory answer-key alarm" if key_cells else "") + ". The first row of each block, without "
        "a bug, counts false alarms.}",
        r"\label{tab:supplement-complete}",
        r"\begin{tabular}{@{}ll" + "r" * (len(CHECKS) + bool(key_cells)) + r"@{}}\toprule",
        r"\head{Condition} & \head{Bug} & " + columns + r" \\ \midrule",
    ])
    for condition in model["conditions"]:
        records = [row for row in results["model"]["records"] if row["condition"] == condition["id"]]
        for index, branch in enumerate(["clean", *model["faults"]]):
            values = [sum(row["alarms"][check] for row in records if row["branch"] == branch) for check in CHECKS]
            if key_cells:
                values.append(key_cells[condition["id"], branch])
            label = "None" if branch == "clean" else SHORT_FAULTS[branch]
            lines.append((CONDITION_LABELS[condition["id"]] if index == 0 else "") + " & " + label
                         + " & " + " & ".join(str(v) for v in values) + r" \\")
        lines.append(r"\addlinespace")
    lines.pop()
    lines.extend([
        r"\bottomrule\end{tabular}\end{table}",
        r"\subsection{Study 2: suites of joint-spread checks}",
        "With four checks per suite, "
        f"{suites['clean']['raw_any_false_alarm']['count']} of {suites['clean']['raw_any_false_alarm']['n']} suites "
        r"of correct samples raised at least one false alarm (95\% interval \CleanRawAnyLow{} to "
        r"\CleanRawAnyHigh\%), and "
        f"{suites['clean']['holm_any_false_alarm']['count']} "
        r"after Holm's correction (\CleanHolmAnyLow{} to \CleanHolmAnyHigh\%). With the spread too small in every "
        f"condition, {suites['reduced_spread']['raw_any_alarm']['count']} suites noticed "
        r"(\SpreadRawAnyLow{} to \SpreadRawAnyHigh\%), and "
        f"{suites['reduced_spread']['holm_any_alarm']['count']} after the correction "
        r"(\SpreadHolmAnyLow{} to \SpreadHolmAnyHigh\%). Table~\ref{tab:supplement-covariance} gives each "
        "condition. The shuffle left the sorted samples of every step and series unchanged; the largest change of "
        f"the CRPS was {scientific_tex(max_crps)}.",
        r"An exploratory analysis of the stored $p$-values (protocol 2.2) first showed that Fisher's test answers "
        r"the other question. It noticed the small spread in \FisherSpreadSuites{} of \SuitesPerVariant{} suites, "
        r"with \FisherCleanSuites{} false alarms in \SuitesPerVariant{} (interval \FisherCleanLow{} to "
        r"\FisherCleanHigh\%, against a nominal \SuiteAlphaPercent\%), where Holm noticed it in "
        r"\HolmSpreadSuites, with \HolmCleanSuites. Hochberg's procedure noticed it in \HochbergSpreadSuites{} and "
        r"Simes' test in \SimesSpreadSuites, with \HochbergCleanSuites{} and \SimesCleanSuites{} false alarms.",
        r"\begin{table}[htbp]\centering\small",
        r"\caption{\textbf{Joint-spread checks that rejected in Study 2}, out of "
        f"{covariance['independent_suites']} suites, one by one and after Holm's correction. The first two columns "
        "and the shuffle of independent series are false alarms; the rest is detection.}",
        r"\label{tab:supplement-covariance}",
        r"\begin{tabular}{@{}l*{6}{>{\centering\arraybackslash}p{3em}}@{}}\toprule",
        r" & \multicolumn{2}{c}{\head{Correct}} & \multicolumn{2}{c}{\head{Half shuffled}} & \multicolumn{2}{c}{\head{Spread too small}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"\head{Condition} & Each & Holm & Each & Holm & Each & Holm \\ \midrule",
    ])
    for condition in covariance["conditions"]:
        counts = []
        for variant in covariance["variants"]:
            row = next(row for row in results["covariance"]["condition_summaries"]
                       if row["condition"] == condition["id"] and row["variant"] == variant)
            counts.extend([row["raw"]["count"], row["holm"]["count"]])
        lines.append(CONDITION_LABELS[condition["id"]] + " & " + " & ".join(str(v) for v in counts) + r" \\")
    lines.extend([
        r"\bottomrule\end{tabular}\end{table}",
    ])
    return "\n\n".join(lines) + "\n"


def render_macros(results, manifest, pilot_manifest, followup=None, addendum=None, study3=None, study3_followup=None):
    """Caption and prose macros.

    ``followup`` adds those of the exploratory follow-up (protocol 2.1),
    ``addendum`` those of the second exploratory record (protocol 2.2) and
    ``study3`` (the summary of ``experiments.render_study3.summarize``) those of
    Study 3 (protocol 3.0), and ``study3_followup`` (the data of
    ``experiments.render_study3_followup.collect``) those of protocol 3.1.
    """
    selected = next(row for row in results["model"]["loss_summaries"]
                    if row["condition"] == "random_walk_drifts" and row["fault"] == "stale_recursive_state")
    records = results["model"]["records"]
    clean = {(row["condition"], row["seed"]): row for row in records if row["branch"] == "clean"}
    faulty = [row for row in records if row["condition"] == selected["condition"] and row["branch"] == selected["fault"]]
    from timegym.statistics import paired_t_interval
    differences = [clean[(row["condition"], row["seed"])]["realized_mse"] - row["realized_mse"] for row in faulty]
    delta = paired_t_interval(differences)
    require_conclusion(close_statistics(delta, selected["clean_minus_faulty_mse"]), "caption interval agrees with paired raw losses")
    improved = sum(value < 0 for value in differences)
    require_conclusion(improved == selected["cases_improved_by_repair"], "caption improvement count agrees with raw losses")
    counts = {sum(row["condition"] == condition for row in clean.values())
              for condition in {row["condition"] for row in clean.values()}}
    require_conclusion(counts == {selected["n"]}, "caption has a common case count per condition")
    shared = ("numpy", "pandas", "scipy")
    require_conclusion(pilot_manifest["python"] == manifest["python"]
                       and all(pilot_manifest["versions"][name] == manifest["versions"][name] for name in shared),
                       "both studies ran with the same Python, NumPy, pandas and SciPy versions")
    costs = {**results["model"]["cost_counts"], **results["covariance"]["cost_counts"]}
    suites = {row["variant"]: row for row in results["covariance"]["suite_summaries"]}
    intervals = {"CleanRawAny": suites["clean"]["raw_any_false_alarm"],
                 "CleanHolmAny": suites["clean"]["holm_any_false_alarm"],
                 "SpreadRawAny": suites["reduced_spread"]["raw_any_alarm"],
                 "SpreadHolmAny": suites["reduced_spread"]["holm_any_alarm"]}
    others = [row for row in results["model"]["loss_summaries"]
              if row["fault"] == selected["fault"] and row["condition"] != selected["condition"]]
    require_conclusion(len(others) == 5 and all(row["clean_minus_faulty_mse"]["mean"] < 0 for row in others),
                       "correcting the loop lowers the mean error in the other five conditions")
    values = {"RepairDeltaMean": f"{delta['mean']:.3f}", "RepairDeltaLow": f"{delta['ci95'][0]:.3f}",
              "RepairDeltaHigh": f"{delta['ci95'][1]:.3f}", "RepairImproved": improved,
              "CasesPerCondition": selected["n"], "CasesPerRow": len(clean),
              "StudyPython": manifest["python"], "StudyNumPy": manifest["versions"]["numpy"],
              "StudyPandas": manifest["versions"]["pandas"], "StudySciPy": manifest["versions"]["scipy"],
              "StudySklearn": manifest["versions"]["scikit-learn"],
              "StudySklearnFits": f"{costs['sklearn_fits']:,}",
              "StudyNumPySolves": f"{costs['independent_ridge_solves']:,}",
              "StudyCovarianceChecks": f"{costs['covariance_checks']:,}",
              "StudyCalibrationEnsembles": f"{costs['calibration_ensembles']:,}"}
    for name, stat in intervals.items():
        values[name + "Low"], values[name + "High"] = (f"{100 * bound:.0f}" for bound in stat["ci95"])
    text = "% Generated from frozen supplement records; do not edit.\n" + "".join(
        f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in values.items())
    if followup is not None:
        text += followup_text(results, records, clean, followup)
    if addendum is not None:
        text += addendum_text(results, addendum)
    if study3 is not None:
        from .render_study3 import check_study3_conclusions, macros_text
        check_study3_conclusions(study3)
        require_conclusion(all(found == [manifest["versions"][name]]
                               for name, found in study3["records"]["versions"].items()),
                           "Study 3 ran with the NumPy, pandas, SciPy and scikit-learn versions of Study 2")
        text += macros_text(study3)
    if study3_followup is not None:
        from .render_study3_followup import macros_text as followup_macros_text
        text += followup_macros_text(study3_followup)
    return text


def followup_text(results, records, clean, followup):
    from .render_followup import followup_macros
    repair = followup["repair_mechanism"]
    recorded = next(row for row in results["model"]["loss_summaries"]
                    if row["condition"] == repair["condition"] and row["fault"] == repair["fault"])
    require_conclusion(close_statistics(repair["frozen_clean_minus_faulty_reference_mse"],
                                        recorded["clean_minus_faulty_reference_mse"]),
                       "the follow-up quotes the frozen clean-minus-faulty distance from the answer key")
    closer = sum(answer_key_error(row) < answer_key_error(clean[(row["condition"], row["seed"])])
                 for row in records if row["condition"] == repair["condition"] and row["branch"] == repair["fault"])
    require_conclusion(closer == repair["faulty_closer_to_answer_key"],
                       "the follow-up count of faulty cases closer to the answer key agrees with the frozen records")
    return "% Exploratory follow-up chosen after the Study 2 results were known (protocol 2.1,\n" \
        "% experiments/results-v2-followup); do not edit.\n" + "".join(
            f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in followup_macros(followup).items())


def addendum_text(results, addendum):
    from .render_addendum import addendum_macros, variant_summaries
    frozen = {row["variant"]: row for row in results["covariance"]["suite_summaries"]}
    def count(stat):
        return None if stat is None else (stat["count"], stat["n"])

    for variant, row in variant_summaries(addendum).items():
        detected, false = row["suites_with_any_rejection"], row["suites_rejecting_a_true_null"]
        require_conclusion(all(count(ours[method]) == count(frozen[variant][key])
                               for ours, kind in ((detected, "alarm"), (false, "false_alarm"))
                               for method in ("raw", "holm") for key in [f"{method}_any_{kind}"]),
                           f"the addendum's raw and Holm suite counts for {variant} equal the frozen ones")
    return "% Second exploratory record, chosen after the Study 2 results and the follow-up were known\n" \
        "% (protocol 2.2, experiments/results-v2-addendum); do not edit.\n" + "".join(
            f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in addendum_macros(addendum).items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "experiments/results-v2")
    parser.add_argument("--paper-dir", type=Path, default=ROOT / "paper")
    parser.add_argument("--followup-dir", type=Path, default=None,
                        help="exploratory follow-up record (default experiments/results-v2-followup)")
    parser.add_argument("--addendum-dir", type=Path, default=None,
                        help="second exploratory record (default experiments/results-v2-addendum)")
    parser.add_argument("--study3-dir", type=Path, default=None,
                        help="Study 3 records (default experiments/results-v3)")
    parser.add_argument("--pilot-manifest", type=Path, default=ROOT / "experiments/results/manifest.json",
                        help="Study 1 manifest whose software versions must match (default the recorded one)")
    args = parser.parse_args()
    path = args.results_dir / "results.json"
    results = json.loads(path.read_text())
    manifest = json.loads((args.results_dir / "manifest.json").read_text())
    validate_recorded_results(path, results, manifest)
    from .render_followup import FOLLOWUP_DIR, load_followup
    followup, _ = load_followup(args.followup_dir if args.followup_dir else FOLLOWUP_DIR)
    from .render_addendum import ADDENDUM_DIR, load_addendum
    addendum, _ = load_addendum(args.addendum_dir if args.addendum_dir else ADDENDUM_DIR)
    args.paper_dir.mkdir(parents=True, exist_ok=True)
    fragment = args.paper_dir / "generated-supplement.tex"
    fragment.write_text(render_tex(results, manifest, followup))
    pilot_manifest = json.loads(args.pilot_manifest.read_text())
    from .render_study3 import RESULTS, load_study3, summarize
    study3 = summarize(load_study3(args.study3_dir if args.study3_dir else RESULTS))
    from .render_study3_followup import collect
    (args.paper_dir / "generated-macros.tex").write_text(render_macros(results, manifest, pilot_manifest, followup,
                                                                             addendum, study3, collect()))
    print(json.dumps({"tables": str(fragment), "macros": str(args.paper_dir / "generated-macros.tex")}))


if __name__ == "__main__":
    main()
