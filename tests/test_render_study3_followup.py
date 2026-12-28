"""The follow-up to Study 3: its records match their manifests and the plan, and the stored tables, the appendix and
the numbers in the paper follow from the records. Nothing is computed again: no model is fitted.
"""
from __future__ import annotations

import json
import re

import pytest

from experiments import followup_common as followup, render_study3_followup as render
from experiments.common import sha256

ROOT = followup.ROOT
CORRECTED = {"experiments/followup_common.py", "experiments/run_followup_network.py"}  # after the runs; see the guide


@pytest.mark.parametrize("stored, again, same", [
    ("a,1.23456\n", "a,1.23457\n", True),
    ("a,1.23456\n", "a,1.24456\n", False),
    ("a,1.2\n", "b,1.2\n", False),
    ("a,1.2\n", "a,1.2,3\n", False),
    ("a,-1e-07\n", "a,-1.00001e-07\n", True),
    ("study2,3\n", "study2,4\n", False),
])
def test_stored_tables_may_differ_by_rounding_only(stored, again, same):
    assert render.same_text(stored, again) is same


@pytest.fixture(scope="module")
def data():
    return render.collect()


def manifests():
    return [followup.RESULTS / "network/manifest.json", *sorted((followup.RESULTS / "errors").glob("*.manifest.json"))]


def test_every_record_names_the_plan_and_the_code_that_ran():
    paths = manifests()
    assert len(paths) == 1 + len(render.MODELS)
    for path in paths:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["plan_commit"] == "fc679be4f7bd66c810dde51cdbc5b28bc0fface1", path.name
        changed = {name for name, digest in manifest["source_files"].items() if sha256(ROOT / name) != digest}
        assert changed <= CORRECTED and "experiments/protocol-v3-followup.json" in manifest["source_files"], path.name


def test_the_network_results_are_the_ones_in_their_manifest():
    folder = followup.RESULTS / "network"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["results_sha256"] == sha256(folder / "results.json")


def test_the_stored_summary_and_appendix_follow_from_the_records(data):
    for name, text in render.summary_files(data).items():
        assert render.same_text((followup.RESULTS / "summary" / name).read_text(encoding="utf-8"), text), name
    appendix = (ROOT / "paper/generated-followup.tex").read_text(encoding="utf-8")
    assert render.same_text(appendix, render.render_tex(data))


def test_the_manuscript_uses_exactly_the_numbers_that_are_generated(data):
    macros = render.followup_macros(data)
    manuscript = (ROOT / "paper/main.tex").read_text(encoding="utf-8")
    assert set(re.findall(r"\\(Follow[A-Za-z]+)", manuscript)) == set(macros)
    assert (ROOT / "paper/generated-macros.tex").read_text(encoding="utf-8").count(render.macros_text(data)) == 1


def test_every_expectation_of_the_plan_is_answered(data):
    answers = data["summary"]["expectations"]
    assert [item["expected"] for item in answers] == followup.load_protocol()["expectations"]
    assert [item["held"] for item in answers] == [True, True, False, False, True, True, True]


def test_what_the_paper_says_about_the_split_holds(data):
    parts = {(row["model"], row["pattern"], row["noise_sd"]): row for row in data["split"]}
    walk = "random_walk", 0.5
    assert parts["ridge_quick_start", *walk]["wrong_model_share"] < 0.1
    assert parts["seasonal_naive", *walk]["wrong_model_share"] > 0.9
    assert parts["hgb_lags", "trend", 0.5]["wrong_model_share"] > 0.99
    assert parts["ets", "cycles", 0.5]["wrong_model_share"] > 0.9
    assert parts["ets", "seasonal", 0.5]["wrong_model_share"] < 0.1
    network = [parts["trained_network", "noise", noise] for noise in (0.5, 2.0)]
    assert all(row["wrong_model"] > 10 for row in network)  # it goes on fitting noise: the appendix says so


def test_the_two_scores_that_match_the_right_model_are_the_ones_the_paper_names(data):
    shown = [row for row in data["against"] if row["model"] in render.SHOWN]
    level = {(row["model"], row["pattern"], row["noise_sd"]) for row in shown if row["verdict"] != "worse"}
    assert level == {("auto_arima", "cycles", 0.5), ("chronos_small", "mean_reverting", 2.0)}
    gaps = [row["right_model"] - row["score"] for row in shown if row["verdict"] == "worse"]
    assert 0 < min(gaps) < 1 and max(gaps) > 90  # "from less than a point to nearly the whole score"
