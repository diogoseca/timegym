"""What a forecaster is told besides the history: a dictionary on each case, given to a fit or predict parameter named context."""

import warnings

import numpy as np
import pandas as pd
import pytest

from timegym import (
    Case,
    ForecastTask,
    LastValueForecaster,
    Pattern,
    Pipeline,
    Scenario,
    SeasonalMeanForecaster,
    TestReport,
    cases_from_series,
)
from timegym.checks import check_shift_equivariance
from timegym.diagnostics import compare_reports, evaluate_forecast


def prices(seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-01", "2022-12-30")
    return pd.Series(100 + rng.standard_normal(len(dates)).cumsum(), index=dates, name="close")


class RegimeModel:
    """A short memory in a volatile market, a long one in a calm market."""

    def fit(self, history, context):
        days = 5 if context["regime"] == "volatile" else 60
        self.level = history.iloc[-days:].mean().item()

    def predict(self, future_index):
        return [self.level] * len(future_index)


CALLS = []  # what fit was called with; the pipeline copies each model, so the log lives outside it


@pytest.fixture
def calls():
    CALLS.clear()
    yield CALLS
    CALLS.clear()


class Recorder:
    def predict(self, future_index):
        return [0.0] * len(future_index)


class TakesHistoryOnly(Recorder):
    def fit(self, history):
        CALLS.append(("history only",))


class TakesContext(Recorder):
    def fit(self, history, context):
        CALLS.append(("context", dict(context)))
        context["changed by the model"] = True


class TakesContextOptionally(Recorder):
    def fit(self, history, context=None):
        CALLS.append(("context", context))


class TakesStarArgs(Recorder):
    def fit(self, *args):
        CALLS.append(("args", len(args)))


class TakesContextByKeywordOnly(Recorder):
    def fit(self, history, *, context):
        CALLS.append(("context", context))


class TakesContextByPositionOnly(Recorder):
    def fit(self, history, context, /):
        CALLS.append(("context", context))


class TakesContextAfterSomethingElse(Recorder):
    def fit(self, history, exog=None, context=None):
        CALLS.append(("exog and context", exog, context))


class TakesSomethingElse(Recorder):
    """A model written before 1.17: its optional second argument is not the context."""

    def fit(self, history, exog=None):
        CALLS.append(("exog", exog))


class TakesSomethingElseByKeyword(Recorder):
    def fit(self, history, **options):
        CALLS.append(("options", options))


class NamesTheHistoryContext(Recorder):
    """A model written before 1.16.1, when the history was called context."""

    def fit(self, context):
        CALLS.append(("history", type(context).__name__))


class NamesTheHistoryContextAndTakesMore(Recorder):
    def fit(self, context, exog=None):
        CALLS.append(("history and exog", type(context).__name__, exog))


def regime_cases():
    return cases_from_series(
        prices(),
        origins=["2020-03-31", "2021-06-30"],
        horizon=20,
        context=[{"regime": "volatile"}, {"regime": "calm"}],
    )


def test_a_task_holds_a_checked_plain_copy_of_its_context():
    history, future = pd.DataFrame({"y": [1.0, 2.0, 3.0]}), pd.RangeIndex(3, 5)
    assert ForecastTask(history, future).context == {}
    assert ForecastTask(history, future, None).context == {}
    given = {"store": "north", "size": np.int64(1200), "share": np.float32(0.5), "open": np.bool_(True),
             "weekdays": (1, 2, 3), "owner": {"since": 2019, "note": None}}
    task = ForecastTask(history, future, given)
    assert task.context == {"store": "north", "size": 1200, "share": 0.5, "open": True,
                            "weekdays": [1, 2, 3], "owner": {"since": 2019, "note": None}}
    assert type(task.context["size"]) is int and type(task.context["open"]) is bool
    given["store"] = "south"
    assert task.context["store"] == "north"


@pytest.mark.parametrize("context, error, message", [
    (["north"], TypeError, "context must be a dictionary"),
    ({1: "north"}, TypeError, "context keys must be text"),
    ({"prices": np.arange(3.0)}, TypeError, r"context\['prices'\] is a ndarray.*tolist"),
    ({"opened": pd.Timestamp("2020-01-01")}, TypeError, r"context\['opened'\] is a Timestamp"),
    ({"share": float("nan")}, ValueError, r"context\['share'\] is nan.*None when it is missing"),
    ({"owner": {"since": [2019, object()]}}, TypeError, r"context\['owner'\]\['since'\]\[1\] is a object"),
])
def test_a_context_must_be_plain_text_numbers_and_lists(context, error, message):
    with pytest.raises(error, match=message):
        ForecastTask(pd.DataFrame({"y": [1.0, 2.0]}), pd.RangeIndex(2, 4), context)


def test_fit_gets_the_context_only_in_a_parameter_named_context(calls):
    history, future = pd.DataFrame({"y": np.arange(10.0)}), range(10, 12)
    told = {"region": "north"}
    for model, expected in [
        (TakesHistoryOnly, [("history only",)]),
        (TakesContext, [("context", told)]),
        (TakesContextOptionally, [("context", told)]),
        (TakesContextByKeywordOnly, [("context", told)]),
        (TakesContextByPositionOnly, [("context", told)]),
        (TakesContextAfterSomethingElse, [("exog and context", None, told)]),
        (TakesStarArgs, [("args", 1)]),
        (TakesSomethingElse, [("exog", None)]),
        (TakesSomethingElseByKeyword, [("options", {})]),
        (NamesTheHistoryContext, [("history", "DataFrame")]),
        (NamesTheHistoryContextAndTakesMore, [("history and exog", "DataFrame", None)]),
    ]:
        calls.clear()
        Pipeline(model()).predict(history, future, context=told)
        assert calls == expected, model.__name__
    calls.clear()
    Pipeline(TakesContext()).predict(history, future)
    assert calls == [("context", {})]


def _predicts(function):
    """A model whose predict is ``function``, with its own signature, so TimeGym reads that signature."""
    return type("Predicts", (TakesHistoryOnly,), {"predict": function})()


def _record(*call):
    CALLS.append(call)


def test_predict_gets_the_context_only_in_a_parameter_named_context(calls):
    history, future = pd.DataFrame({"y": np.arange(10.0)}), range(10, 12)
    told = {"region": "north"}

    def dates_only(self, future_index):
        _record("dates only")
        return [0.0] * len(future_index)

    def named(self, future_index, context):
        _record("context", context)
        return [0.0] * len(future_index)

    def optional(self, future_index, context=None):
        _record("context", context)
        return [0.0] * len(future_index)

    def keyword_only(self, future_index, *, context):
        _record("context", context)
        return [0.0] * len(future_index)

    def position_only(self, future_index, context, /):
        _record("context", context)
        return [0.0] * len(future_index)

    def something_else(self, future_index, exog=None):
        _record("exog", exog)
        return [0.0] * len(future_index)

    def first_named_context(self, context):
        _record("dates", len(context))
        return [0.0] * len(context)

    for function, expected in [
        (dates_only, ("dates only",)),
        (named, ("context", told)),
        (optional, ("context", told)),
        (keyword_only, ("context", told)),
        (position_only, ("context", told)),
        (something_else, ("exog", None)),
        (first_named_context, ("dates", 2)),
    ]:
        calls.clear()
        Pipeline(_predicts(function)).predict(history, future, context=told)
        assert calls == [("history only",), expected], function.__name__


class SeesTheContextTwice:
    def fit(self, history, context):
        CALLS.append(("fit", dict(context)))
        context["changed in fit"] = True

    def predict(self, future_index, context):
        CALLS.append(("predict", dict(context)))
        context["changed in predict"] = True
        return [0.0] * len(future_index)


def test_fit_and_predict_get_the_same_context_each_in_its_own_copy(calls):
    cases = cases_from_series(prices(), ["2020-03-31", "2021-06-30"], horizon=5, context={"exchange": "NYSE"})
    Pipeline(SeesTheContextTwice()).run(cases=cases)
    assert calls == [("fit", {"exchange": "NYSE"}), ("predict", {"exchange": "NYSE"})] * 2
    assert [case.task.context for case in cases] == [{"exchange": "NYSE"}] * 2


def test_the_shift_check_tells_predict_the_context_too(calls):
    history = pd.DataFrame({"y": np.arange(30.0)})
    check_shift_equivariance(Pipeline(SeesTheContextTwice()), history, pd.RangeIndex(30, 34), context={"period": 7})
    assert calls == [("fit", {"period": 7}), ("predict", {"period": 7})] * 2


def test_a_second_argument_for_something_else_keeps_its_default(calls):
    """A model with fit(self, history, exog=None) is fitted as it was before contexts existed."""
    cases = cases_from_series(prices(), ["2020-03-31", "2021-06-30"], horizon=5)
    told = cases_from_series(prices(), ["2020-03-31", "2021-06-30"], horizon=5, context={"exchange": "NYSE"})
    for given in (cases, told):
        calls.clear()
        Pipeline(TakesSomethingElse()).run(cases=given)
        assert calls == [("exog", None)] * 2
    calls.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_shift_equivariance(Pipeline(TakesSomethingElse()), pd.DataFrame({"y": np.arange(10.0)}), range(10, 12),
                                 context={"exchange": "NYSE"})
    assert calls == [("exog", None)] * 2


def test_a_model_gets_a_copy_it_may_change(calls):
    cases = cases_from_series(prices(), ["2020-03-31", "2021-06-30"], horizon=5, context={"exchange": "NYSE"})
    Pipeline(TakesContext()).run(cases=cases)
    assert [call[1] for call in calls] == [{"exchange": "NYSE"}] * 2
    assert [case.task.context for case in cases] == [{"exchange": "NYSE"}] * 2


def test_cases_from_series_takes_one_context_or_one_per_origin():
    same = cases_from_series(prices(), ["2020-03-31", "2021-06-30"], horizon=20, context={"exchange": "NYSE"})
    assert [case.task.context for case in same] == [{"exchange": "NYSE"}] * 2
    assert same[0].task.context is not same[1].task.context
    assert [case.task.context for case in regime_cases()] == [{"regime": "volatile"}, {"regime": "calm"}]
    assert all(case.task.context == {} for case in cases_from_series(prices(), [100], horizon=5))
    assert "context" not in regime_cases()[0].manifest  # a run records it from the task
    with pytest.raises(ValueError, match="context has 1 dictionaries for 2 origins"):
        cases_from_series(prices(), [100, 200], horizon=5, context=[{"regime": "calm"}])
    with pytest.raises(TypeError, match=r"context\[1\] must be a dictionary"):
        cases_from_series(prices(), [100, 200], horizon=5, context=[{"regime": "calm"}, "volatile"])
    with pytest.raises(ValueError, match="manifest key 'context' is kept"):
        cases_from_series(prices(), [100], horizon=5, manifest={"context": "mine"})


def test_a_run_records_the_context_and_splits_results_by_it(tmp_path):
    cases = regime_cases()
    result = Pipeline(RegimeModel()).run(cases=cases)
    table = result.metrics
    assert list(table.columns[:3]) == ["kind", "origin", "regime"]
    assert table["regime"].tolist() == ["volatile", "calm"]
    assert [entry.manifest["context"] for entry in result.cases] == [{"regime": "volatile"}, {"regime": "calm"}]
    by_regime = table.groupby("regime")["mae"].mean()
    assert set(by_regime.index) == {"volatile", "calm"}
    saved = TestReport.load(result.save(tmp_path / "report.json"))
    pd.testing.assert_frame_equal(saved.metrics, table)
    baseline = Pipeline(LastValueForecaster()).run(cases=cases)
    assert "regime" in baseline.metrics  # what the cases were told, whether or not the model listened
    comparison = result.compare(baseline, metric="mae", by="regime")
    assert "regime volatile" in str(comparison) and "regime calm" in str(comparison)
    pd.testing.assert_frame_equal(compare_reports(result, baseline, metric="mae", by="regime").table, comparison.table)
    with pytest.raises(ValueError, match="has no label, manifest key or context key 'sector'"):
        result.compare(baseline, metric="mae", by="sector")


def test_a_context_key_named_like_a_column_keeps_both():
    cases = cases_from_series(prices(), [300], horizon=5, context={"mae": "told", "origin": "told", "x": 1})
    table = Pipeline(LastValueForecaster()).run(cases=cases).metrics
    assert table["context.mae"].tolist() == ["told"] and table["context.origin"].tolist() == ["told"]
    assert table["x"].tolist() == [1]
    assert table["origin"].tolist() == ["2020-02-24"] and np.isfinite(table["mae"]).all()


def test_runs_without_a_context_keep_their_columns_and_records():
    result = Pipeline(LastValueForecaster()).run(cases=cases_from_series(prices(), [300], horizon=5))
    assert list(result.metrics.columns) == ["kind", "origin", "mae", "mase", "mse"]
    assert "context" not in result.cases[0].manifest
    scenario = Pipeline(LastValueForecaster()).run([Scenario("ar1", 30, 4)], instances=2)
    assert all("context" not in entry.manifest for entry in scenario.cases)


def test_built_in_models_ignore_the_context():
    history, future = pd.DataFrame({"y": np.arange(30.0)}), pd.RangeIndex(30, 34)
    for model in (LastValueForecaster(), SeasonalMeanForecaster(period=4), [_ridge()]):
        plain = Pipeline(model).predict(history, future)
        told = Pipeline(model).predict(history, future, context={"store_size": 1200})
        np.testing.assert_array_equal(plain.point, told.point)


def _ridge():
    from sklearn.linear_model import Ridge

    return Ridge()


def test_a_manifest_context_that_disagrees_with_the_task_is_refused():
    case = regime_cases()[0]
    mine = Case(case.task, case.observed, None, {**case.manifest, "context": {"regime": "calm"}})
    with pytest.raises(ValueError, match=r"cases\[0\].manifest\['context'\] is kept for case.task.context"):
        Pipeline(LastValueForecaster()).run(cases=[mine])
    same = Case(case.task, case.observed, None, {**case.manifest, "context": {"regime": "volatile"}})
    forecast = Pipeline(LastValueForecaster()).predict(case.task.history, case.task.future_index)
    assert evaluate_forecast(same, forecast).manifest["context"] == {"regime": "volatile"}


def test_the_shift_check_tells_both_forecasts_the_same_context(calls):
    history = pd.DataFrame({"y": np.arange(30.0)})
    check_shift_equivariance(Pipeline(TakesContext()), history, pd.RangeIndex(30, 34), context={"period": 7})
    assert [call[1]["period"] for call in calls] == [7, 7]


def simulate_known_season(rng, history, horizon, noise):
    """A cycle whose length differs between series; the forecaster is told it."""
    period = int(rng.choice([7, 12, 24]))
    steps = np.arange(history + horizon)
    cycle = np.sin(2 * np.pi * steps / period)
    return dict(
        values=cycle + noise * rng.standard_normal(len(steps)),
        mean=cycle[history:],
        variance=np.full(horizon, noise**2),
        context={"period": period},
    )


class SeasonalMeanOfGivenLength:
    def fit(self, history, context):
        self.model = SeasonalMeanForecaster(period=context["period"])
        self.model.fit(history)

    def predict(self, future_index):
        return self.model.predict(future_index)


KNOWN_SEASON = Pattern(
    key="known_season",
    title="A season of known length",
    aka="a cycle of 7, 12 or 24 steps; the forecaster is told which",
    predictable="The cycle, once its length is known.",
    unpredictable="The noise around it.",
    simulate=simulate_known_season,
    attainable_by=SeasonalMeanOfGivenLength(),
)


def test_your_own_pattern_can_tell_the_forecaster_and_its_attainable_model():
    told = Pipeline(SeasonalMeanOfGivenLength()).run([KNOWN_SEASON], instances=4, simulate_attainable=True)
    guessed = Pipeline(SeasonalMeanForecaster(period=12)).run([KNOWN_SEASON], instances=4)
    told.assert_passed()
    assert set(told.metrics["period"]) <= {7, 12, 24} and len(set(told.metrics["period"])) > 1
    scores, guessed_scores = told.scorecard.table["score"], guessed.scorecard.table["score"]
    assert told.scorecard.table["noise"].iloc[0] == "Low noise"
    assert scores.iloc[0] > guessed_scores.iloc[0] + 20  # told the length, against always guessing 12
    assert np.isfinite(told.scorecard.table["attainable"]).all()


class SeasonalMeanToldWhenForecasting:
    """The same forecasts as SeasonalMeanOfGivenLength, told the length in predict instead of fit."""

    def fit(self, history):
        self.history = history

    def predict(self, future_index, context):
        model = SeasonalMeanForecaster(period=context["period"])
        model.fit(self.history)
        return model.predict(future_index)


def test_your_own_pattern_tells_predict_too():
    in_fit = Pipeline(SeasonalMeanOfGivenLength()).run([KNOWN_SEASON], instances=3, simulate_attainable=True)
    at_predict = Pattern(
        key="known_season",
        title="A season of known length",
        aka="a cycle of 7, 12 or 24 steps; the forecaster is told which",
        predictable="The cycle, once its length is known.",
        unpredictable="The noise around it.",
        simulate=simulate_known_season,
        attainable_by=SeasonalMeanToldWhenForecasting(),
    )
    in_predict = Pipeline(SeasonalMeanToldWhenForecasting()).run([at_predict], instances=3, simulate_attainable=True)
    pd.testing.assert_frame_equal(in_fit.metrics, in_predict.metrics)
    for column in ("score", "attainable"):
        np.testing.assert_allclose(in_fit.scorecard.table[column], in_predict.scorecard.table[column])


def test_the_built_in_rows_tell_the_forecaster_nothing(calls):
    Pipeline(TakesContext()).run(["trend", "seasonal"], instances=1)
    assert calls and all(call == ("context", {}) for call in calls)


def test_a_bad_context_from_simulate_names_the_pattern():
    def simulate_bad(rng, history, horizon, noise):
        values = rng.standard_normal(history + horizon)
        return dict(values=values, mean=np.zeros(horizon), variance=np.ones(horizon), context={"when": object()})

    bad = Pattern("bad", "Bad", "a bad context", "nothing", "everything", simulate=simulate_bad)
    with pytest.raises(TypeError, match=r"pattern 'bad': simulate: context\['when'\] is a object"):
        Pipeline(LastValueForecaster()).run([bad], instances=1)


def test_the_example_from_the_docs_runs_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = Pipeline(RegimeModel()).run(cases=regime_cases())
        result.metrics.groupby("regime")["mae"].mean()
