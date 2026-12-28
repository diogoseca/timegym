"""The labels of generated series: ``index=`` in ``Pipeline.run`` and ``scenario_grid``."""
import pickle

import numpy as np
import pandas as pd
import pytest

from timegym import (Forecast, LastValueForecaster, MeanForecaster, Pattern, Pipeline, Scenario,
                     SeasonalMeanForecaster, TestReport, cases_from_series, scenario_grid)

MONTHS = pd.period_range("1990-01", periods=200, freq="M")


class LineFromZero:
    """Fits a line to steps counted from 0 and reads it at the labels: wrong unless they start at 0."""

    def fit(self, history):
        self.line = np.polyfit(np.arange(len(history)), history["y"], 1)

    def predict(self, future_index):
        return np.polyval(self.line, future_index)


class WiderUnderDates:
    """Forecasts the mean with a band that is twice as wide on a DatetimeIndex."""

    def fit(self, history):
        self.mean = history["y"].mean()
        self.half = history["y"].std() * (2 if isinstance(history.index, pd.DatetimeIndex) else 1)

    def predict(self, future_index):
        point = np.full((len(future_index), 1), self.mean)
        band = np.stack([point - self.half, point, point + self.half], axis=-1)
        return Forecast(future_index, point=point, quantiles=band, levels=(0.1, 0.5, 0.9))


@pytest.mark.parametrize("index, first, last", [
    ("D", pd.Timestamp("2001-01-01"), pd.Timestamp("2001-02-13")),
    ("MS", pd.Timestamp("2001-01-01"), pd.Timestamp("2004-08-01")),
    (1000, 1000, 1043),
    (np.int64(-5), -5, 38),
    (MONTHS, pd.Period("1990-01"), pd.Period("1993-08")),
    (pd.date_range("2024-01-01", periods=44, tz="Europe/Lisbon"), pd.Timestamp("2024-01-01", tz="Europe/Lisbon"),
     pd.Timestamp("2024-02-13", tz="Europe/Lisbon")),
], ids=["days", "month starts", "from 1000", "from -5", "own months", "own time zone"])
def test_an_index_changes_the_labels_and_nothing_else(index, first, last):
    keys = ["trend", "cycles", "mostly_zeros", "unrelated_input"]  # Gaussian, Kalman, simulated and with an input
    plain = scenario_grid(keys, [0.5], history_length=40, horizon=4)
    relabelled = scenario_grid(keys, [0.5], history_length=40, horizon=4, index=index)
    for before, after in zip(plain, relabelled):
        assert (after.scenario.kind, after.scenario.history_length, after.scenario.horizon) == (
            before.scenario.kind, 40, 4)
        old, new = before.scenario.generate(3), after.scenario.generate(3)
        labels = new.task.history.index.append(new.task.future_index)
        assert (labels[0], labels[-1], len(labels)) == (first, last, 44)
        for same in ("observed", "reference"):
            assert getattr(new, same).index.equals(new.task.future_index)
        assert np.array_equal(new.task.history, old.task.history)
        assert np.array_equal(new.observed, old.observed)
        for part in ("mean", "variance", "covariance"):
            assert np.array_equal(getattr(new.reference, part), getattr(old.reference, part))
        assert np.array_equal(new.reference.sample(5, seed=1), old.reference.sample(5, seed=1))
        assert new.reference.forecast(n_samples=5).validate(new.task) == []
        assert new.task.inputs.index.equals(labels) and new.task.known_ahead == old.task.known_ahead
        assert np.array_equal(new.task.inputs, old.task.inputs)
        assert "index" not in old.manifest
        assert {key: value for key, value in new.manifest.items() if key != "index"} == old.manifest


def test_no_index_leaves_the_series_as_they_were():
    result = Pipeline(LastValueForecaster()).run(["trend"], instances=1, keep_data=True)
    assert isinstance(result.cases[0].case.task.history.index, pd.RangeIndex)
    assert "index" not in result.cases[0].manifest


@pytest.mark.parametrize("index", ["D", "MS", "h", "B", 1000, MONTHS], ids=str)
def test_a_forecaster_that_ignores_the_labels_scores_the_same(index):
    keys = ["seasonal", "random_walk", "unrelated_input"]
    plain = Pipeline(SeasonalMeanForecaster(period=12)).run(keys, instances=3)
    relabelled = Pipeline(SeasonalMeanForecaster(period=12)).run(keys, instances=3, index=index)
    pd.testing.assert_frame_equal(relabelled.scorecard.table, plain.scorecard.table)
    with pytest.warns(UserWarning, match="only large regressions"):
        comparison = relabelled.scorecard.compare(plain.scorecard)
    assert set(comparison.table["change"]) == {"unchanged"}


def test_a_forecaster_that_misreads_the_labels_shows():
    pipeline = Pipeline(LineFromZero())
    plain, moved, dated = (pipeline.run(["trend"], instances=20, index=index).scorecard for index in (None, 1000, "D"))
    assert plain.table["score"].min() > 90
    assert moved.table["score"].max() < 1 and not moved.table["failed_checks"].any()  # wrong, and no check says so
    assert set(moved.compare(plain).table["change"]) == {"changed and worse"}
    assert (dated.table["failed_checks"] == 20).all()  # it crashes on dates


def test_two_runs_that_differ_only_in_labels_compare_on_any_metric(tmp_path):
    """The scorecard reads the point forecast; a band that depends on the labels shows in the run's own metrics."""
    pipeline = Pipeline(WiderUnderDates())
    plain, dated = (pipeline.run(["noise"], instances=20, index=index) for index in (None, "D"))
    assert set(dated.scorecard.compare(plain.scorecard).table["change"]) == {"unchanged"}
    assert dated.compare(plain, metric="pinball").table.loc[0, "verdict"] == "worse"
    dated.save(tmp_path / "dated.json")
    assert TestReport.load(tmp_path / "dated.json").compare(plain.report, metric="pinball").table.loc[0, "verdict"] == "worse"
    with pytest.raises(ValueError, match="manifest key 'seed' is 1"):
        pipeline.run(["noise"], instances=20, seed=1, index="D").compare(plain, metric="pinball")


def test_an_index_of_your_own_cases_still_tells_them_apart():
    """Only a series TimeGym drew is the same series under another ``index``; a manifest key of yours is yours."""
    series = pd.Series(np.arange(20.0), name="y")
    runs = [Pipeline(LastValueForecaster()).run(cases=cases_from_series(series, origins=[10], horizon=2,
                                                                        manifest={"index": name}))
            for name in ("FTSE", "DAX")]
    with pytest.raises(ValueError, match="manifest key 'index' is 'FTSE'"):
        runs[0].compare(runs[1], metric="mae")


@pytest.mark.parametrize("index", ["D", 1000])
def test_a_saved_report_replays_under_its_labels(index, tmp_path):
    result = Pipeline(LastValueForecaster()).run(["trend", "unrelated_input"], instances=1, index=index)
    assert result.cases[0].manifest["index"] == index
    result.save(tmp_path / "report.json")
    report = TestReport.load(tmp_path / "report.json")
    for case in range(len(report.cases)):
        assert report.replay_case(case).metadata["replay"]["reproduced"]


def test_a_report_says_which_own_index_it_had_and_that_it_cannot_replay_it(tmp_path):
    result = Pipeline(LastValueForecaster()).run(["trend"], instances=1, index=MONTHS)
    assert result.cases[0].manifest["index"] == {"dtype": "period[M]", "first": "1990-01", "last": "2001-12"}
    result.save(tmp_path / "report.json")
    with pytest.raises(ValueError, match="drawn under an index of your own, from 1990-01 to 2001-12"):
        TestReport.load(tmp_path / "report.json").replay_case(0)


def test_scenarios_you_built_and_patterns_of_your_own_take_an_index():
    built = [Scenario("trend", history_length=30, horizon=3), Scenario("ar1", history_length=50, horizon=5, n_targets=2)]
    result = Pipeline(LastValueForecaster()).run(built, instances=1, index="D", keep_data=True)
    assert [len(entry.case.task.history) for entry in result.cases] == [30, 50]
    assert all(entry.case.task.history.index[0] == pd.Timestamp("2001-01-01") for entry in result.cases)

    def flat(rng, history_length, horizon, noise):
        return {"values": rng.normal(0, noise, history_length + horizon), "mean": np.zeros(horizon),
                "variance": np.full(horizon, noise ** 2)}

    own = Pattern("flat", "Flat", "", "", "", simulate=flat, attainable_by=MeanForecaster())
    card = Pipeline(MeanForecaster()).run([own], instances=2, index="D", simulate_attainable=True).scorecard
    assert (card.table["attainable"] > 90).all()


def test_a_scenario_without_lengths_takes_an_index():
    class Plain:
        kind = "plain"

        def generate(self, seed=None):
            return Scenario("trend", history_length=30, horizon=3).generate(seed)

    result = Pipeline(LastValueForecaster()).run([Plain()], instances=1, index="D", keep_data=True)
    assert result.cases[0].case.task.future_index[-1] == pd.Timestamp("2001-02-02")


def test_a_dated_run_draws_and_pickles():
    result = Pipeline(LastValueForecaster()).run(["trend"], instances=1, index="MS", keep_data=True)
    result.plot_forecasts()
    result.scorecard.plot()
    assert pickle.loads(pickle.dumps(result)).scorecard.table.equals(result.scorecard.table)


@pytest.mark.parametrize("index, error, message", [
    ("weekly", ValueError, "index='weekly' gives no dates from 2001-01-01: Invalid frequency"),
    ("2024-01-01", ValueError, r'or a pandas Index of your own, such as pd.date_range\("2024-01-01"'),
    ("-1D", ValueError, "increase from step to step"),
    (MONTHS[::-1], ValueError, "increase from step to step"),
    (pd.Index([1, 1, 2]), ValueError, "increase from step to step"),
    (MONTHS[:100], ValueError, "index has 100 labels, but each series needs 144"),
    (True, TypeError, "got a bool"),
    (1.5, TypeError, "got a float"),
    (["2024-01-01", "2024-01-02"], TypeError, "got a list"),
], ids=str)
def test_an_index_that_labels_nothing_is_refused_before_anything_is_drawn(index, error, message, monkeypatch):
    monkeypatch.setattr(Scenario, "generate", lambda *args, **kwargs: pytest.fail("a series was drawn"))
    with pytest.raises(error, match=message):
        Pipeline(LastValueForecaster()).run(["trend"], instances=1, index=index)
    with pytest.raises(error, match=message):
        Pipeline(LastValueForecaster()).run([Scenario("trend", history_length=120, horizon=24)], index=index)


def test_your_own_cases_keep_their_labels():
    cases = cases_from_series(pd.Series(np.arange(20.0), name="y"), origins=[10], horizon=2)
    with pytest.raises(ValueError, match="your cases carry labels of their own"):
        Pipeline(LastValueForecaster()).run(cases=cases, index="D")


def test_the_grid_runs_on_a_history_shorter_than_a_cycle():
    card = Pipeline(LastValueForecaster()).run(instances=1, history_length=8, horizon=4).scorecard
    assert not card.table["failed_checks"].any() and card.table["score"].notna().all()
