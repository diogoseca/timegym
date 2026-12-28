"""Protocol 3.1: the arithmetic of the error split, the trained network, the plan and its two runners.

Toy pipelines and seeds below 1,000,000 only; nothing here runs a planted bug of the study or a registered series.
"""
import json
import math

import numpy as np
import pandas as pd
import pytest

from experiments import error_split, followup_common, run_followup_errors, run_followup_network, trained_network
from experiments import study3_common as common
from experiments.study3_learners import SeedStream
from test_study3_harness import EQUIVALENT, STATEFUL, WRONG, source, toy_config



def history(rows=120, series=2, seed=5):
    values = np.random.default_rng(seed).normal(size=(rows, series)).cumsum(axis=0)
    return pd.DataFrame(values, columns=[f"y{i}" for i in range(series)])


# The arithmetic -------------------------------------------------------------------------------------------------


def test_the_two_parts_add_up_to_the_points_lost():
    rng = np.random.default_rng(1)
    unavoidable, short, long = np.full(50, 4.0), rng.chisquare(1, 50), 0.2 * rng.chisquare(1, 40)
    found = error_split.split(unavoidable, short, long)
    lost = 100 * short.mean() / (4 + short.mean())
    assert found["lost"]["points"] == pytest.approx(lost)
    assert found["wrong_model"]["points"] + found["estimation"]["points"] == pytest.approx(lost)
    assert found["wrong_model_share"] == pytest.approx(long.mean() / short.mean())
    for part in ("lost", "wrong_model", "estimation"):
        assert found[part]["low"] < found[part]["points"] < found[part]["high"]


def test_more_history_that_hurts_gives_a_negative_estimation_part():
    found = error_split.split(np.ones(10), np.linspace(1, 2, 10), np.linspace(3, 4, 10))
    assert found["estimation"]["points"] < 0 and found["wrong_model_share"] == 1.0


def test_a_model_without_error_loses_nothing():
    found = error_split.split(np.ones(5), np.zeros(5), np.zeros(5))
    assert found["lost"]["points"] == 0 and found["wrong_model"] == {"points": 0.0, "low": 0.0, "high": 0.0}
    assert found["wrong_model_share"] is None


def test_the_score_interval_is_the_packages():
    from timegym import LastValueForecaster, Pipeline

    card = Pipeline(LastValueForecaster()).run(["trend"], instances=6, seed=11).scorecard
    row = card.table.iloc[0]
    from timegym.grid import scenario_grid
    from timegym.scorecard import _series_avoidable

    scenario = scenario_grid(["trend"])[0].scenario
    unavoidable = [float(np.mean(scenario.generate(seed=11 + i).reference.variance)) for i in range(6)]
    found = error_split.score_with_interval(unavoidable, _series_avoidable(card)[0])
    assert (found["score"], found["low"], found["high"]) == pytest.approx(
        (row["score"], row["score_low"], row["score_high"]))


def test_the_ratio_to_the_right_model_and_its_verdict():
    rng = np.random.default_rng(2)
    right = rng.chisquare(1, 100) + 0.01
    assert error_split.compare_with_right_model(np.ones(100), right, right)["verdict"] == "level"
    worse = error_split.compare_with_right_model(np.ones(100), 5 * right, right)
    assert worse["ratio"] == pytest.approx(5) and worse["low"] == pytest.approx(5) and worse["verdict"] == "worse"
    assert error_split.compare_with_right_model(np.ones(100), right / 2, right)["verdict"] == "better"


def test_mean_intervals_reach_further_up_and_cover_a_skewed_mean():
    rng = np.random.default_rng(3)
    hits = 0
    for _ in range(400):
        mean, low, high = error_split.mean_interval(rng.chisquare(1, 100))
        assert math.log(high / mean) == pytest.approx(1.1 * math.log(mean / low))
        hits += low <= 1 <= high
    assert hits >= 370  # 95% would be 380; 370 leaves more than two standard errors


def test_the_spread_over_training_seeds():
    truth = np.zeros(4)
    forecasts = np.array([[1.0, 1, 1, 1], [3.0, 3, 3, 3]])
    found = error_split.seed_parts(forecasts, truth)
    assert found["errors"] == [1.0, 9.0] and found["seed_spread"] == 2.0 and found["average_forecast"] == 3.0


@pytest.mark.parametrize("bad", ([1.0], [1.0, -1.0], [1.0, math.nan]))
def test_errors_must_be_usable(bad):
    with pytest.raises(ValueError):
        error_split.mean_interval(bad)


# The network ----------------------------------------------------------------------------------------------------


def forecast(learner, data, entropy=(1, 2)):
    model = trained_network.build(learner, SeedStream(list(entropy)), n_targets=data.shape[1])
    return np.asarray(model.fit(data).predict(pd.RangeIndex(len(data), len(data) + 6)).point)


@pytest.mark.filterwarnings("error")
def test_the_network_finishes_and_a_shift_moves_it_exactly():
    data = history()
    first = forecast("network_matched_seed", data)
    for shift in (10.0, np.array([7.0, -11.0])):
        np.testing.assert_allclose(forecast("network_matched_seed", data + shift) - shift, first, atol=1e-8)


def test_seeds_are_matched_or_free():
    matched = trained_network.build("network_matched_seed", SeedStream([1, 2]))
    free = trained_network.build("network_free_seed", SeedStream([1, 2]))
    data, index = history(), pd.RangeIndex(120, 126)
    points = {name: [np.asarray(model.clone_unfitted().fit(data).predict(index).point) for _ in range(2)]
              for name, model in (("matched", matched), ("free", free))}
    np.testing.assert_array_equal(*points["matched"])
    assert not np.array_equal(*points["free"])
    np.testing.assert_array_equal(points["matched"][0], points["free"][0])  # both start from the first seed


def test_the_plan_states_the_networks_settings():
    text = followup_common.load_protocol()["part_network"]["network"]["settings"]
    stated = text.split("MLPRegressor(", 1)[1].split(") on the rows", 1)[0]
    assert eval(f"dict({stated})") == trained_network.SETTINGS
    with pytest.raises(ValueError, match="learner must be"):
        trained_network.build("ridge", SeedStream([1]))


# The plan -------------------------------------------------------------------------------------------------------


def test_the_plan_covers_every_model_and_its_series_do_not_overlap_by_accident():
    protocol = followup_common.load_protocol()
    part = protocol["part_errors"]
    assert set(part["history_lengths"]) == set(run_followup_errors.MODELS)
    spans = sorted((first, first + count) for first, count in part["series"].values())
    assert all(stop <= start for (_, stop), (start, _) in zip(spans, spans[1:]))
    zoo = common.case_seeds(common.load_protocol(), "zoo_series")
    assert run_followup_errors.series_seeds(protocol, "ets", 120)[:len(zoo)] == zoo
    assert len(run_followup_errors.series_seeds(protocol, "auto_arima", 1920)) == 40
    assert len(run_followup_errors.series_seeds(protocol, "attainable_mark", 120)) == 200


def test_a_run_needs_a_committed_and_pushed_plan(monkeypatch):
    answers = {"status": " M experiments/trained_network.py"}
    monkeypatch.setattr(followup_common, "_git", lambda *arguments: answers.get(arguments[0], ""))
    with pytest.raises(RuntimeError, match="not committed"):
        followup_common.registration()
    answers.update(status="", log="abc", branch="")
    with pytest.raises(RuntimeError, match="not on the remote"):
        followup_common.registration()
    answers.update(branch="origin/x", show="2026-12-28")
    assert followup_common.registration() == {"plan_commit": "abc", "plan_committed": "2026-12-28"}


# The runners ----------------------------------------------------------------------------------------------------


def test_the_planted_bug_run_on_toys(tmp_path):
    config = toy_config(tmp_path, workers=4)
    config.update(conditions=config["conditions"][:1], generic_per_learner=1, calibrated_cases=3,
                  checks_by_class=common.load_protocol()["part_2_learners"]["checks_by_class"])
    config["seeds"] = {name: seeds[:1] for name, seeds in config["seeds"].items()}
    config["seeds"]["classification"] = [list(range(5000, 5012))]
    generic = [source("equivalent", EQUIVALENT, "cosmic_ray"), source("stateful", STATEFUL, "cosmic_ray")]
    result = run_followup_network.run(config, [source("wrong", WRONG, "catalogue")], generic,
                                      {"name": "mean", "index": 0}, {"name": "noisy", "index": 1})
    assert result["shift_classification"]["mean"]["class"] == "exact"
    assert result["evaluated"] == ["wrong", "stateful"]
    matched, unmatched = result["matched_seed"], result["different_seeds"]
    assert matched["checks"] == ["scalar_shift", "scores", "target_shift"]

    def paired(arm):
        rows = {item["id"]: item["conditions"]["toy_white_noise"] for item in arm["sources"]}
        return np.array(rows["wrong"]["statistical"]["paired"]["differences"])

    assert len(paired(matched)) == 6 and len(paired(unmatched)) == 6
    assert not np.allclose(paired(matched), paired(unmatched))  # the clean forecasts keep their own seeds
    shifted = result["calibrated_shift"]
    assert shifted["checks"] == ["calibrated_shift"]
    assert shifted["clean"]["toy_white_noise"]["calibrated_shift"]["cases"] == 3


@pytest.mark.parametrize("model", ("right_model", "last_value", "ridge_quick_start", "context_parroting"))
def test_errors_of_one_cell(model):
    protocol = followup_common.load_protocol()
    record = run_followup_errors.run_cell(model, 12, 40, [11, 12, 13], 1, protocol)
    assert record["pattern"] == "mean_reverting" and record["history_length"] == 40
    assert len(record["avoidable"]) == len(record["unavoidable"]) == 3 and min(record["avoidable"]) > 0
    json.dumps(record, allow_nan=False)


def test_a_network_gets_the_same_seeds_in_cells_that_are_one_problem_for_it():
    protocol = followup_common.load_protocol()
    noise, level = (run_followup_errors.run_cell("trained_network", cell, 40, [11, 12], 3, protocol)
                    for cell in (0, 3))
    assert (noise["pattern"], level["pattern"]) == ("noise", "level")
    ratios = [np.array(item["by_training_seed"]) / np.array(item["unavoidable"])[:, None] for item in (noise, level)]
    np.testing.assert_allclose(*ratios, rtol=1e-5)
    assert len(noise["seed_spread"]) == 2 and noise["fits"] == 6 and noise["stopped_at_limit"] == 0


def test_an_invalid_forecast_is_refused():
    from timegym.grid import scenario_grid

    task = scenario_grid(["trend"], history_length=40)[0].scenario.generate(seed=3).task
    with pytest.raises(RuntimeError, match="output checks"):
        run_followup_errors.point_of(np.full(24, np.nan), task)


def test_finished_units_are_read_back(tmp_path, monkeypatch):
    protocol = followup_common.load_protocol()
    path = tmp_path / "unit.json"
    arguments = (str(path), "commit", "last_value", 0, 40, [11, 12], 1, protocol)
    first = run_followup_errors._unit(arguments)
    monkeypatch.setattr(run_followup_errors, "run_cell", lambda *_: pytest.fail("the unit ran again"))
    assert run_followup_errors._unit(arguments) == first
