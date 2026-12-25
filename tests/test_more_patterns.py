"""The rows asked for by name (MORE_PATTERNS) and the kinds of series behind them."""
import pickle

import numpy as np
import pandas as pd
import pytest

import timegym
from timegym import MORE_PATTERNS, PATTERNS, LastValueForecaster, Pattern, Pipeline, Scenario, scenario_grid
from timegym import grid, scorecard
from timegym.pipeline import _replay_case

DEFAULT_KEYS = ["noise", "level", "trend", "seasonal", "trend_seasonal", "level_shift", "mean_reverting",
                "cycles", "random_walk", "random_walk_drift"]
MORE_KEYS = ["damped_trend", "growing_season", "drifting_season", "short_memory", "two_seasons", "outliers",
             "mostly_zeros", "unrelated_input"]


def history_of(case):
    return case.task.history.to_numpy()[:, 0]


def test_more_patterns_are_asked_for_by_name_and_leave_the_default_card_alone():
    assert list(PATTERNS) == DEFAULT_KEYS
    assert list(MORE_PATTERNS) == MORE_KEYS
    assert timegym.MORE_PATTERNS is grid.MORE_PATTERNS and "MORE_PATTERNS" in timegym.__all__
    assert [cell.pattern for cell in scenario_grid()][::2] == DEFAULT_KEYS
    cells = scenario_grid(["trend", "damped_trend"])
    assert [cell.definition for cell in cells] == [PATTERNS["trend"]] * 2 + [MORE_PATTERNS["damped_trend"]] * 2
    assert [cell.pattern for cell in scenario_grid(MORE_PATTERNS)][::2] == MORE_KEYS


def test_a_run_on_the_more_patterns_uses_their_stored_attainable_marks(monkeypatch):
    def no_simulation(*args, **kwargs):
        raise AssertionError("a stored attainable mark was simulated again")

    monkeypatch.setattr(scorecard, "_attainable_score", no_simulation)
    card = Pipeline(LastValueForecaster()).run(MORE_PATTERNS, instances=2).scorecard
    stored = {(key, sd): value for key in MORE_KEYS for sd, value in scorecard._ATTAINABLE[key].items()}
    assert dict(zip(zip(card.table["pattern"], card.table["noise_sd"]), card.table["attainable"])) == stored
    assert set(stored.values()) <= set(np.arange(0, 1001) / 10)


def test_an_own_pattern_cannot_take_a_more_patterns_key_and_an_unknown_key_names_both_lists():
    own = Pattern("damped_trend", "Mine", "", "", "", simulate=lambda rng, n, h, s: None)
    with pytest.raises(ValueError, match="the key 'damped_trend' belongs to a built-in pattern"):
        scenario_grid([own])
    with pytest.raises(ValueError, match=r"patterns must be keys from PATTERNS .* or MORE_PATTERNS .*'short_memory'"):
        scenario_grid(["weather"])


def test_a_more_patterns_row_pickles_as_itself_and_its_cases_replay():
    for pattern in MORE_PATTERNS.values():
        assert pickle.loads(pickle.dumps(pattern)) is pattern
    result = Pipeline(LastValueForecaster()).run(["drifting_season", "short_memory", "mostly_zeros",
                                                  "unrelated_input"], instances=1)
    assert pickle.loads(pickle.dumps(result)).scorecard.table.equals(result.scorecard.table)
    for index in range(len(result.report.cases)):
        assert _replay_case(result.report, index).metadata["replay"]["reproduced"]



def test_a_case_from_a_row_this_version_lacks_is_refused_on_replay(monkeypatch):
    result = Pipeline(LastValueForecaster()).run(["unrelated_input"], instances=1)
    monkeypatch.setattr(grid, "_WRAPPERS", {})
    with pytest.raises(ValueError, match="scorecard row 'unrelated_input' that this version of TimeGym does not have"):
        _replay_case(result.report, 0)


def test_the_unrelated_input_row_draws_the_random_walk_rows_series_and_hands_it_another_walk_known_ahead():
    for noise in (0.5, 2.0):
        plain = PATTERNS["random_walk"].build(noise, 120, 24).generate(seed=7)
        case = MORE_PATTERNS["unrelated_input"].build(noise, 120, 24).generate(seed=7)
        pd.testing.assert_frame_equal(case.task.history, plain.task.history)
        pd.testing.assert_frame_equal(case.observed, plain.observed)
        np.testing.assert_array_equal(case.reference.mean, plain.reference.mean)
        np.testing.assert_array_equal(case.reference.covariance, plain.reference.covariance)
        assert case.manifest == {**plain.manifest, "kind": "unrelated_input", "wraps": "random_walk"}
        assert list(case.task.inputs.columns) == ["indicator"] and tuple(case.task.known_ahead) == ("indicator",)
        assert case.task.inputs.index.equals(plain.task.history.index.append(plain.task.future_index))
        assert case.task.inputs["indicator"].notna().all()
    steps = np.diff(case.task.inputs["indicator"].to_numpy())
    assert abs(steps.std() - 0.5) < 0.1 and abs(steps.mean()) < 0.15
    row = MORE_PATTERNS["unrelated_input"].build(2.0, 120, 24)
    pd.testing.assert_frame_equal(row.generate(seed=7).task.inputs, case.task.inputs)
    assert not row.generate(seed=8).task.inputs.equals(case.task.inputs)
    assert row.kind == "unrelated_input" and (row.history_length, row.horizon) == (120, 24)


class LevelOnInput:
    """Regress the series on the input, both as they are."""

    def fit(self, history, inputs):
        self.slope_, self.intercept_ = np.polyfit(inputs["indicator"], history.iloc[:, 0], 1)
        return self

    def predict(self, future_index, inputs):
        return self.intercept_ + self.slope_ * inputs["indicator"].to_numpy()


def test_a_model_that_leaves_the_input_out_scores_as_on_the_random_walk_row_and_one_that_leans_on_it_loses():
    plain = Pipeline(LastValueForecaster()).run(["random_walk"]).scorecard.table
    card = Pipeline(LastValueForecaster()).run(["unrelated_input"]).scorecard.table
    assert card["score"].tolist() == plain["score"].tolist()
    assert card["attainable"].tolist() == plain["attainable"].tolist()
    leaning = Pipeline(LevelOnInput()).run(["unrelated_input"]).scorecard.table
    assert (leaning["score"] < card["score"] - 10).all()

def test_the_damped_trend_answer_key_without_noise_continues_the_last_step_and_flattens():
    phi, sigma, horizon = 0.9, 0.2, 10
    case = Scenario("damped_trend", 50, horizon, {"phi": phi, "sigma": sigma}).generate(seed=4)
    y = history_of(case)
    sums = np.cumsum(phi ** np.arange(1, horizon + 1))
    np.testing.assert_allclose(case.reference.mean[:, 0], y[-1] + (y[-1] - y[-2]) * sums, atol=1e-8)
    reach = [(1 - phi ** (h - np.arange(1, h + 1) + 1)) / (1 - phi) for h in range(1, horizon + 1)]
    np.testing.assert_allclose(case.reference.variance[:, 0], [sigma ** 2 * np.sum(r ** 2) for r in reach],
                               rtol=1e-6, atol=1e-10)
    assert case.manifest["conditioning"]["reference_method"] == "kalman_filter"


def test_the_drifting_season_answer_key_without_noise_repeats_the_last_cycle():
    case = Scenario("seasonal_random_walk", 40, 30, {"period": 12, "sigma": 0.7}).generate(seed=2)
    y = history_of(case)
    steps = np.arange(30)
    np.testing.assert_allclose(case.reference.mean[:, 0], y[40 - 12 + steps % 12], atol=1e-8)
    np.testing.assert_allclose(case.reference.variance[:, 0], 0.49 * (steps // 12 + 1), rtol=1e-8)


def test_the_short_memory_answer_key_matches_the_innovations_recursion():
    theta, sigma, mean = -0.6, 1.5, 3.0
    case = Scenario("ma1", 30, 5, {"mean": mean, "theta": theta, "sigma": sigma}).generate(seed=9)
    variance, predicted = 1 + theta ** 2, 0.0  # in units of sigma squared, from the stationary start
    for value in history_of(case) - mean:
        predicted, variance = theta * (value - predicted) / variance, 1 + theta ** 2 - theta ** 2 / variance
    np.testing.assert_allclose(case.reference.mean[:, 0], [mean + predicted] + [mean] * 4, atol=1e-8)
    np.testing.assert_allclose(case.reference.variance[:, 0], sigma ** 2 * np.array([variance] + [1 + theta ** 2] * 4),
                               rtol=1e-8)


def test_the_growing_season_answer_key_is_its_pattern():
    case = Scenario("multiplicative_seasonal", 24, 12, {"sigma": 0.3}).generate(seed=1)
    steps = np.arange(24, 36)
    np.testing.assert_allclose(case.reference.mean[:, 0],
                               (5.0 + 0.1 * steps) * (1 + 0.3 * np.sin(2 * np.pi * steps / 12)))
    np.testing.assert_allclose(case.reference.variance[:, 0], 0.09)


def test_the_two_seasons_answer_key_is_both_cycles():
    case = Scenario("double_seasonal", 60, 12, {"mean": 2.0, "amplitude2": 3.0, "sigma": 0.4}).generate(seed=1)
    steps = np.arange(60, 72)
    np.testing.assert_allclose(case.reference.mean[:, 0],
                               2.0 + np.sin(2 * np.pi * steps / 7) + 3.0 * np.sin(2 * np.pi * steps / 30))
    np.testing.assert_allclose(case.reference.variance[:, 0], 0.16)


def test_outliers_spike_the_history_only_and_the_answer_key_is_the_level():
    spiky = Scenario("outliers", 200, 50, {"mean": 3.0, "sigma": 0.1, "outlier_rate": 0.1, "outlier_size": -6.0})
    clean = Scenario("outliers", 200, 50, {"mean": 3.0, "sigma": 0.1, "outlier_rate": 0.0, "outlier_size": -6.0})
    case, plain = spiky.generate(seed=2), clean.generate(seed=2)
    jumps = history_of(case) - history_of(plain)
    assert set(np.round(jumps, 12)) == {0.0, -6.0} and 10 < np.sum(jumps != 0) < 30
    np.testing.assert_array_equal(case.observed, plain.observed)
    np.testing.assert_allclose(case.reference.mean, 3.0)
    assert case.manifest["conditioning"]["outliers"] == "history_only"


def test_intermittent_counts_are_whole_numbers_and_the_answer_key_has_their_exact_moments():
    scenario = Scenario("intermittent", 400, 8, {"rate": [0.2, 0.5], "size": [5.0, 1.3], "sigma": [1.5, 2.0]},
                        n_targets=2)
    case = scenario.generate(seed=3)
    values = case.task.history.to_numpy()
    assert np.all(values == np.round(values)) and values.min() == 0 and set(np.unique(values)) - {0} >= {1, 5}
    assert (values == 0).mean(axis=0)[0] > 0.7
    rng = np.random.default_rng(0)
    sizes = np.maximum(1, np.round([5.0, 1.3] + rng.standard_normal((400_000, 2)) * [1.5, 2.0]))
    draws = (rng.random((400_000, 2)) < [0.2, 0.5]) * sizes
    np.testing.assert_allclose(case.reference.mean[0], draws.mean(axis=0), rtol=0.01)
    np.testing.assert_allclose(case.reference.variance[0], draws.var(axis=0), rtol=0.02)
    assert np.count_nonzero(case.reference.covariance - np.diag(np.diag(case.reference.covariance))) == 0
    assert case.reference.kind == case.manifest["reference_kind"] == "analytic_moments_simulation"
    futures = case.reference.sample(20_000, seed=1)
    assert futures.shape == (20_000, 8, 2) and np.all(futures == np.round(futures))
    np.testing.assert_allclose(futures.mean(axis=(0, 1)), case.reference.mean[0], rtol=0.03)
    assert case.reference.quantile((0.5,))[0, 0, 0] == 0.0


def test_intermittent_sizes_with_no_spread_are_the_rounded_size():
    case = Scenario("intermittent", 50, 4, {"rate": 1.0, "size": 2.4, "sigma": 0.0}).generate(seed=0)
    np.testing.assert_array_equal(case.task.history, 2.0)
    np.testing.assert_allclose(case.reference.mean, 2.0)
    np.testing.assert_allclose(case.reference.variance, 0.0, atol=1e-12)


@pytest.mark.parametrize("kind, parameters", [
    ("double_seasonal", {}),
    ("outliers", {"correlation": 0.5}),
    ("intermittent", {}),
    ("damped_trend", {"noise": 0.8}),
    ("multiplicative_seasonal", {}),
    ("seasonal_random_walk", {"period": 4, "noise": 0.5}),
    ("ma1", {"noise": 1.0}),
    ("damped_trend", {"noise": 0.5, "correlation": 0.6}),
])
def test_each_answer_key_holds_what_happens_over_many_draws(kind, parameters):
    targets = 2 if "correlation" in parameters else 1
    scenario = Scenario(kind, 30, 6, parameters, n_targets=targets)
    whitened = []
    for seed in range(300):
        case = scenario.generate(seed=seed)
        miss = (case.observed.to_numpy() - case.reference.mean).ravel()
        whitened.append(np.linalg.solve(np.linalg.cholesky(case.reference.covariance), miss))
    whitened = np.array(whitened)
    assert np.abs(whitened.mean(axis=0)).max() < 0.25
    assert 0.75 < whitened.var(axis=0).min() and whitened.var(axis=0).max() < 1.3


def test_measurement_noise_keeps_the_hidden_path():
    for kind in ("damped_trend", "seasonal_random_walk", "ma1"):
        clean = Scenario(kind, 40, 4).generate(seed=5)
        noisy = Scenario(kind, 40, 4, {"noise": 1e-6}).generate(seed=5)
        np.testing.assert_allclose(noisy.task.history, clean.task.history, atol=1e-4)
        assert Scenario(kind, 40, 4, {"noise": 1.0}).display_name.endswith("+ measurement noise")


@pytest.mark.parametrize("kind, parameters, message", [
    ("damped_trend", {"phi": 1.0}, "damped_trend requires abs\\(phi\\) < 1"),
    ("seasonal_random_walk", {"period": 12.5}, "whole number of steps per cycle"),
    ("seasonal_random_walk", {"period": 1}, "whole number of steps per cycle"),
    ("multiplicative_seasonal", {"noise": 1.0}, "Unsupported parameters"),
    ("ma1", {"phi": 0.5}, "Unsupported parameters"),
    ("ma1", {"theta": [0.1, 0.2]}, "theta must be scalar"),
    ("double_seasonal", {"period2": 7.0}, "two different periods"),
    ("double_seasonal", {"period2": 0.0}, "period2 must be positive"),
    ("outliers", {"outlier_rate": 1.5}, "outlier_rate is a chance per step"),
    ("outliers", {"noise": 1.0}, "Unsupported parameters"),
    ("intermittent", {"rate": [0.1, -0.1]}, "rate is a chance per step"),
    ("intermittent", {"correlation": 0.3}, "intermittent targets are independent"),
])
def test_settings_a_kind_cannot_take_are_refused(kind, parameters, message):
    with pytest.raises(ValueError, match=message):
        Scenario(kind, parameters=parameters, n_targets=2)


def test_the_kinds_have_plain_labels():
    assert {kind: Scenario(kind).display_name for kind in
            ("damped_trend", "multiplicative_seasonal", "seasonal_random_walk", "ma1", "double_seasonal",
             "outliers", "intermittent")} == {
        "damped_trend": "Damped trend", "multiplicative_seasonal": "Trend × seasonality + white noise",
        "seasonal_random_walk": "Seasonal random walk", "ma1": "MA(1)",
        "double_seasonal": "Two seasonal cycles + white noise", "outliers": "White noise + outliers in the history",
        "intermittent": "Intermittent counts"}


def test_each_row_family_finds_its_noise_free_answer_key_closely():
    for key in MORE_KEYS:
        pattern = MORE_PATTERNS[key]
        case = pattern.build(0.05, 120, 24).generate(seed=3)
        model = type(pattern.attainable_by)(*pattern.attainable_by.params().values()) \
            if hasattr(pattern.attainable_by, "params") else type(pattern.attainable_by)()
        forecast = model.fit(case.task.history).predict(case.task.future_index)
        error = np.mean((forecast - case.reference.mean[:, 0]) ** 2)
        assert error < 0.1 * np.mean(case.reference.variance), key


@pytest.mark.parametrize("length", [3, 5, 8, 13])
def test_each_row_family_forecasts_from_a_short_history(length):
    history = pd.DataFrame({"y": np.linspace(1.0, 2.0, length) + np.sin(np.arange(length))})
    for pattern in MORE_PATTERNS.values():
        model = pickle.loads(pickle.dumps(pattern.attainable_by))
        forecast = model.fit(history).predict(pd.RangeIndex(length, length + 6))
        assert forecast.shape == (6,) and np.all(np.isfinite(forecast)), pattern.key
