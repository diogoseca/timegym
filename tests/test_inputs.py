"""Values that change from step to step and are not forecast: an inputs table on each case, with the columns known
ahead listed, given to a fit or predict parameter named inputs."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from timegym import (
    Case,
    DriftForecaster,
    ForecastTask,
    LastValueForecaster,
    MeanForecaster,
    Pattern,
    Pipeline,
    SeasonalMeanForecaster,
    TestReport,
    cases_from_series,
)
from timegym.checks import check_shift_equivariance
from timegym.diagnostics import evaluate_forecast
from timegym.models import SklearnForecaster
from timegym.target import DifferenceTransform

DAYS = pd.date_range("2024-01-01", periods=180, freq="D")


def shop(seed=2):
    """The promotion example from the docs: sales with a lift on promoted days, the plan, and whether it rained."""
    rng = np.random.default_rng(seed)
    promo = pd.Series(rng.random(180) < 0.2, index=DAYS)
    sales = pd.Series(20 + 15 * promo.astype(int) + rng.normal(0, 3, 180), index=DAYS, name="sales")
    table = pd.DataFrame({"promo": promo, "raining": rng.random(180) < 0.3}, index=DAYS)
    return sales, table


class LevelPlusPromotion:
    """The recent level without promotions, plus the lift that promotions gave in the history."""

    def fit(self, history, inputs):
        sold, on_promo = history["sales"], inputs["promo"] == 1
        self.level = sold[~on_promo].iloc[-28:].mean()
        self.lift = sold[on_promo].mean() - sold[~on_promo].mean()
        return self

    def predict(self, future_index, inputs):
        return self.level + self.lift * inputs["promo"].to_numpy()


CALLS = []  # what fit and predict were handed; the pipeline copies each model, so the log lives outside it


@pytest.fixture
def calls():
    CALLS.clear()
    yield CALLS
    CALLS.clear()


def _model(fit=None, predict=None):
    """A model class whose fit and predict log what they are handed."""

    def plain_fit(self, history):
        return self

    def plain_predict(self, future_index):
        return [0.0] * len(future_index)

    return type("Logged", (), {"fit": fit or plain_fit, "predict": predict or plain_predict})


def _one_case(known_ahead=("promo",), **options):
    sales, table = shop()
    return cases_from_series(sales, [90], horizon=14, inputs=table, known_ahead=known_ahead, **options)[0]


def test_fit_gets_every_column_on_the_history_and_predict_the_known_ahead_ones(calls):
    def fit(self, history, inputs):
        CALLS.append(("fit", history.index, inputs))

    def predict(self, future_index, inputs):
        CALLS.append(("predict", future_index, inputs))
        return [0.0] * len(future_index)

    case = _one_case()
    Pipeline(_model(fit, predict)()).run(cases=[case])
    (_, history_dates, at_fit), (_, future_dates, at_predict) = calls
    assert at_fit.index.equals(history_dates) and at_fit.index.equals(case.task.history.index)
    assert list(at_fit.columns) == ["promo", "raining"]
    assert at_predict.index.equals(future_dates) and at_predict.index.equals(case.task.future_index)
    assert list(at_predict.columns) == ["promo"]  # raining is measured: it stops at the origin
    sales, table = shop()
    np.testing.assert_array_equal(at_fit["promo"], table["promo"].iloc[:90].astype(float))
    np.testing.assert_array_equal(at_predict["promo"], table["promo"].iloc[90:104].astype(float))
    assert set(np.unique(at_fit.to_numpy())) <= {0.0, 1.0}  # True/False kept as 1 and 0


def test_the_task_keeps_a_measured_column_empty_after_the_origin():
    task = _one_case().task
    assert task.known_ahead == ("promo",)
    assert task.inputs.index.equals(task.history.index.append(task.future_index))
    assert task.inputs["raining"].iloc[:90].notna().all() and task.inputs["raining"].iloc[90:].isna().all()
    assert task.inputs["promo"].notna().all()


def test_without_known_ahead_nothing_of_the_future_is_shown(calls):
    def predict(self, future_index, inputs):
        CALLS.append(("predict", inputs))
        return [0.0] * len(future_index)

    case = _one_case(known_ahead=None)
    assert case.task.known_ahead == () and case.task.inputs.iloc[90:].isna().all().all()
    Pipeline(_model(predict=predict)()).run(cases=[case])
    handed = [entry for kind, entry in calls if kind == "predict"][0]
    assert handed.shape == (14, 0) and handed.index.equals(case.task.future_index)


def test_a_case_with_no_inputs_hands_the_dates_and_no_columns(calls):
    def fit(self, history, inputs):
        CALLS.append(("fit", inputs))

    def predict(self, future_index, inputs):
        CALLS.append(("predict", inputs))
        return [0.0] * len(future_index)

    sales, _ = shop()
    case = cases_from_series(sales, [90], horizon=14)[0]
    assert case.task.inputs.shape == (104, 0) and case.task.known_ahead == ()
    Pipeline(_model(fit, predict)()).run(cases=[case])
    (_, at_fit), (_, at_predict) = calls
    assert at_fit.shape == (90, 0) and at_fit.index.equals(case.task.history.index)
    assert at_predict.shape == (14, 0) and at_predict.index.equals(case.task.future_index)


def _shapes():
    def named(self, history, inputs):
        CALLS.append(("named", inputs.shape))

    def optional(self, history, inputs=None):
        CALLS.append(("optional", inputs.shape))

    def keyword_only(self, history, *, inputs):
        CALLS.append(("keyword_only", inputs.shape))

    def position_only(self, history, inputs, /):
        CALLS.append(("position_only", inputs.shape))

    def inputs_then_context(self, history, inputs, context):
        CALLS.append(("inputs_then_context", inputs.shape, context))

    def both_by_position(self, history, context, inputs, /):
        CALLS.append(("both_by_position", inputs.shape, context))

    def something_else(self, history, exog=None):
        CALLS.append(("something_else", exog))

    def history_only(self, history):
        CALLS.append(("history_only",))

    return [named, optional, keyword_only, position_only, inputs_then_context, both_by_position, something_else,
            history_only]


@pytest.mark.parametrize("fit", _shapes(), ids=lambda function: function.__name__)
def test_fit_gets_the_inputs_only_in_a_parameter_named_inputs(fit, calls):
    sales, table = shop()
    case = cases_from_series(sales, [90], horizon=14, inputs=table, context={"store": 7})[0]
    Pipeline(_model(fit)()).run(cases=[case])
    expected = {
        "named": ("named", (90, 2)),
        "optional": ("optional", (90, 2)),
        "keyword_only": ("keyword_only", (90, 2)),
        "position_only": ("position_only", (90, 2)),
        "inputs_then_context": ("inputs_then_context", (90, 2), {"store": 7}),
        "both_by_position": ("both_by_position", (90, 2), {"store": 7}),
        "something_else": ("something_else", None),
        "history_only": ("history_only",),
    }
    assert calls == [expected[fit.__name__]]


def test_each_call_gets_its_own_copy(calls):
    def fit(self, history, inputs):
        inputs.iloc[:, :] = -1.0  # a model may change what it is handed

    def predict(self, future_index, inputs):
        CALLS.append(inputs["promo"].min())
        return [0.0] * len(future_index)

    case = _one_case()
    Pipeline(_model(fit, predict)()).run(cases=[case, case])
    assert calls == [0.0, 0.0]
    assert (case.task.inputs["promo"] >= 0).all()


def test_the_docs_example_halves_the_error():
    sales, table = shop()
    cases = cases_from_series(sales, origins=[90, 120, 150], horizon=14, name="sales", inputs=table,
                              known_ahead=["promo"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with_plan = Pipeline(LevelPlusPromotion()).run(cases=cases)
    without_plan = Pipeline(LastValueForecaster()).run(cases=cases)
    assert round(with_plan.metrics["mae"].mean(), 1) == 2.4
    assert round(without_plan.metrics["mae"].mean(), 1) == 6.9


def test_one_table_per_origin_for_values_issued_at_each_origin(calls):
    def predict(self, future_index, inputs):
        CALLS.append(inputs["outlook"].iloc[0])
        return [0.0] * len(future_index)

    sales, _ = shop()
    issued = [pd.DataFrame({"outlook": np.full(180, float(day))}, index=DAYS) for day in (1, 2, 3)]
    cases = cases_from_series(sales, [60, 90, 120], horizon=7, inputs=issued, known_ahead=["outlook"])
    assert [case.task.inputs["outlook"].iloc[0] for case in cases] == [1.0, 2.0, 3.0]
    Pipeline(_model(predict=predict)()).run(cases=cases)
    assert calls == [1.0, 2.0, 3.0]
    with pytest.raises(ValueError, match="inputs has 2 tables for 3 origins; give one per origin"):
        cases_from_series(sales, [60, 90, 120], horizon=7, inputs=issued[:2])
    with pytest.raises(ValueError, match=r"origin 90: inputs\[1\] has no row for 2024-01-01"):
        cases_from_series(sales, [60, 90, 120], horizon=7, inputs=[issued[0], issued[1].iloc[5:], issued[2]])


@pytest.mark.parametrize(
    "column, known, message",
    [
        ("copy", ["s"], "inputs column 's' is a copy of the series 'sales'"),
        ("yesterday", ["s"], "inputs column 's' is the series 'sales' moved 1 step later.*take it out of known_ahead"),
        ("thirteen_days_ago", ["s"], "moved 13 steps later"),
        ("tomorrow", [], "inputs column 's' is the series 'sales' moved 1 step earlier.*take it out of inputs"),
        ("tomorrow", ["s"], "moved 1 step earlier"),
        ("two_weeks_ahead", [], "moved 14 steps earlier"),
    ],
)
def test_a_column_that_shows_what_is_scored_is_refused(column, known, message):
    sales, _ = shop()
    moved = {
        "copy": sales,
        "yesterday": sales.shift(1).bfill(),
        "thirteen_days_ago": sales.shift(13).bfill(),
        "tomorrow": sales.shift(-1).ffill(),
        "two_weeks_ahead": sales.shift(-14).ffill(),
    }[column]
    inputs = pd.DataFrame({"s": moved})
    with pytest.raises(ValueError, match="origin 90: .*" + message):
        cases_from_series(sales, [90], horizon=14, inputs=inputs, known_ahead=known)
    history, future = sales.iloc[:90].to_frame(), DAYS[90:104]
    with pytest.raises(ValueError, match=message):  # the task checks what it can see: the history
        ForecastTask(history, future, inputs=inputs, known_ahead=known)


def test_columns_that_show_nothing_after_the_origin_are_kept():
    sales, _ = shop()
    harmless = pd.DataFrame({
        "two_weeks_ago": sales.shift(14).bfill(),  # known ahead: still before each origin
        "yesterday": sales.shift(1).bfill(),       # measured: stops at the origin
        "same_day": sales,                         # measured: the history holds it anyway
        "fifteen_days_ahead": sales.shift(-15).ffill(),  # beyond the dates scored
    })
    case = cases_from_series(sales, [90], horizon=14, inputs=harmless, known_ahead=["two_weeks_ago"])[0]
    assert list(case.task.inputs.columns) == list(harmless.columns)


def test_a_flag_that_matches_a_constant_series_is_not_a_copy():
    flat = pd.Series(np.zeros(60), index=DAYS[:60], name="returns")  # nothing happened: no answer to give away
    inputs = pd.DataFrame({"halted": np.zeros(60)}, index=DAYS[:60])
    cases_from_series(flat, [40], horizon=10, inputs=inputs, known_ahead=["halted"])


@pytest.mark.parametrize(
    "change, known, error, message",
    [
        (lambda t: t.drop(DAYS[10]), ["promo"], ValueError,
         "inputs has no row for 2024-01-11, a date of the history; every column needs a value on every one"),
        (lambda t: t.drop(DAYS[95]), ["promo"], ValueError,
         r"no row for 2024-04-05, a date to forecast; the known-ahead columns \['promo'\] need"),
        (lambda t: t.astype(float).assign(raining=lambda d: d["raining"].where(d.index != DAYS[3])), ["promo"],
         ValueError, "inputs column 'raining' is empty or infinite on 2024-01-04, a date of the history"),
        (lambda t: t.astype(float).assign(promo=lambda d: d["promo"].where(d.index != DAYS[100])), ["promo"],
         ValueError, "inputs column 'promo' is empty or infinite on 2024-04-10, a date to forecast"),
        (lambda t: t.assign(colour="red"), [], ValueError,
         r"inputs column 'colour' holds .* values; inputs take numbers or True/False .*pd.get_dummies"),
        (lambda t: t, ["price"], ValueError, r"known_ahead names \['price'\], which inputs has no column for"),
        (lambda t: t, ["promo", "promo"], ValueError, "known_ahead names a column more than once"),
        (lambda t: pd.concat([t, t.iloc[:1]]), [], ValueError, "inputs has a date more than once"),
        (lambda t: t.to_numpy(), [], TypeError, "inputs must be a pandas DataFrame with one column per input"),
        (lambda t: None, ["promo"], ValueError, r"known_ahead names \['promo'\], but inputs has no columns"),
    ],
)
def test_a_bad_table_is_refused_with_the_column_and_the_case(change, known, error, message):
    sales, table = shop()
    with pytest.raises(error, match="origin 90: .*" + message):
        cases_from_series(sales, [90], horizon=14, inputs=change(table), known_ahead=known)


def test_a_measured_column_needs_no_values_after_the_origin():
    sales, table = shop()
    measured = table.astype(float)
    measured.loc[DAYS[90]:, "raining"] = np.nan
    case = cases_from_series(sales, [90], horizon=14, inputs=measured, known_ahead="promo")[0]
    assert case.task.known_ahead == ("promo",)
    planned_only = table[["promo"]].iloc[:104]  # rows after the last date to forecast are not needed
    cases_from_series(sales, [90], horizon=14, inputs=planned_only, known_ahead=["promo"])


def test_a_run_records_the_input_names_not_their_values(tmp_path):
    sales, table = shop()
    cases = cases_from_series(sales, [90, 120], horizon=14, inputs=table, known_ahead=["promo"])
    result = Pipeline(LevelPlusPromotion()).run(cases=cases)
    assert result.cases[0].manifest["inputs"] == ["promo", "raining"]
    assert result.cases[0].manifest["known_ahead"] == ["promo"]
    assert list(result.metrics.columns[:4]) == ["kind", "origin", "inputs", "known_ahead"]
    assert result.metrics["inputs"].tolist() == ["promo, raining"] * 2
    assert result.metrics["known_ahead"].tolist() == ["promo"] * 2
    saved = TestReport.load(result.save(tmp_path / "report.json"))
    pd.testing.assert_frame_equal(saved.metrics, result.metrics)
    plain = Pipeline(LastValueForecaster()).run(cases=cases_from_series(sales, [90], horizon=14))
    assert "inputs" not in plain.metrics and "inputs" not in plain.cases[0].manifest


def test_the_manifest_keeps_its_input_keys_for_the_names():
    sales, table = shop()
    with pytest.raises(ValueError, match="manifest key 'inputs' is kept"):
        cases_from_series(sales, [90], horizon=14, manifest={"inputs": "mine"})
    case = _one_case()
    mine = Case(case.task, case.observed, None, {**case.manifest, "known_ahead": "mine"})
    with pytest.raises(ValueError, match=r"cases\[0\].manifest\['known_ahead'\] is kept"):
        Pipeline(LastValueForecaster()).run(cases=[mine])
    forecast = Pipeline(LastValueForecaster()).predict(case.task.history, case.task.future_index)
    assert evaluate_forecast(case, forecast).manifest["inputs"] == ["promo", "raining"]


def test_a_single_forecast_takes_inputs_too():
    sales, table = shop()
    forecast = Pipeline(LevelPlusPromotion()).predict(sales.iloc[:90], DAYS[90:104], inputs=table,
                                                      known_ahead=["promo"])
    promoted = table["promo"].iloc[90:104].to_numpy()
    point = forecast.point.ravel()
    assert np.ptp(point[promoted]) < 1e-9 and np.ptp(point[~promoted]) < 1e-9
    assert point[promoted][0] > point[~promoted][0] + 10


def test_a_target_transform_keeps_the_inputs(calls):
    def predict(self, future_index, inputs):
        CALLS.append(list(inputs.columns))
        return [0.0] * len(future_index)

    sales, table = shop()
    Pipeline(_model(predict=predict)(), target_transform=DifferenceTransform()).predict(
        sales.iloc[:90], DAYS[90:104], inputs=table, known_ahead=["promo"])
    assert calls == [["promo"]]


def test_the_shift_check_hands_both_forecasts_the_same_inputs(calls):
    def predict(self, future_index, inputs):
        CALLS.append(inputs["promo"].sum())
        return [0.0] * len(future_index)

    sales, table = shop()
    check_shift_equivariance(Pipeline(_model(predict=predict)()), sales.iloc[:90].to_frame(), DAYS[90:104],
                             inputs=table, known_ahead=["promo"])
    assert len(calls) == 2 and calls[0] == calls[1] == table["promo"].iloc[90:104].sum()


def test_the_baselines_ignore_the_inputs():
    sales, table = shop()
    history, future = sales.iloc[:90], DAYS[90:104]
    for model in (LastValueForecaster(), SeasonalMeanForecaster(period=7), MeanForecaster(), DriftForecaster()):
        plain = Pipeline(model).predict(history, future)
        handed = Pipeline(model).predict(history, future, inputs=table, known_ahead=["promo"])
        np.testing.assert_array_equal(plain.point, handed.point)


@pytest.mark.parametrize("reduction", ["recursive", "direct", "multioutput"])
def test_the_scikit_learn_route_reads_the_plan_at_the_step_it_forecasts(reduction):
    from sklearn.linear_model import Ridge

    sales, table = shop()
    origins = [90, 120, 150]
    plain = cases_from_series(sales, origins, horizon=14, name="sales")
    told = cases_from_series(sales, origins, horizon=14, name="sales", inputs=table, known_ahead=["promo"])
    measured = cases_from_series(sales, origins, horizon=14, name="sales", inputs=table)  # nothing known ahead
    pipeline = Pipeline(Ridge(), window_length=7, reduction=reduction)
    without = pipeline.run(cases=plain).metrics["mae"]
    pd.testing.assert_series_equal(pipeline.run(cases=measured).metrics["mae"], without)  # measured ones left out
    with_plan = pipeline.run(cases=told).metrics["mae"]
    assert with_plan.mean() < 0.55 * without.mean()  # about 2.3 against 4.9 on these cases


@pytest.mark.parametrize("reduction", ["recursive", "direct", "multioutput"])
def test_a_series_made_by_its_inputs_is_forecast_exactly(reduction):
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(5)
    planned, measured = rng.random(120) < 0.3, rng.normal(size=120)
    inputs = pd.DataFrame({"planned": planned, "measured": measured})
    values = pd.DataFrame({"y": 1 + 3 * planned})  # a misread step would put the plan on the wrong day
    model = SklearnForecaster([LinearRegression()], window_length=2, reduction=reduction, horizon=10)
    model.fit(values.iloc[:110], inputs.iloc[:110])
    forecast = model.predict(pd.RangeIndex(110, 120), inputs.iloc[110:][["planned"]])
    np.testing.assert_allclose(forecast.point[:, 0], values["y"].iloc[110:], atol=1e-8)


def test_the_scikit_learn_route_says_what_it_was_not_handed():
    from sklearn.linear_model import Ridge

    sales, table = shop()
    history, plan = sales.iloc[:90].to_frame(), table.astype(float)
    future = DAYS[90:104]
    with pytest.raises(ValueError, match=r"predict was handed inputs \['promo'\] that fit was not"):
        SklearnForecaster([Ridge()], window_length=7).fit(history).predict(future, plan.iloc[90:104][["promo"]])
    with pytest.raises(ValueError, match="inputs has 89 rows for 90 rows of history"):
        SklearnForecaster([Ridge()], window_length=7).fit(history, plan.iloc[:89])
    model = SklearnForecaster([Ridge()], window_length=7).fit(history, plan.iloc[:90])
    with pytest.raises(ValueError, match="inputs has 13 rows for 14 labels to forecast"):
        model.predict(future, plan.iloc[90:103][["promo"]])
    several = SklearnForecaster([Ridge()], window_length=7, reduction="multioutput", horizon=14).fit(history, plan.iloc[:90])
    with pytest.raises(ValueError, match="the multioutput reduction forecasts all 14 steps at once"):
        several.predict(future[:7], plan.iloc[90:97][["promo"]])
    assert np.isfinite(several.predict(future[:7]).point).all()  # without inputs, fewer steps are fine


def test_a_task_pickled_before_inputs_existed_still_runs():
    sales, _ = shop()
    case = cases_from_series(sales, [90], horizon=14)[0]
    old = pickle.loads(pickle.dumps(case))
    del old.task.__dict__["inputs"], old.task.__dict__["known_ahead"]
    result = Pipeline(LastValueForecaster()).run(cases=[old])
    assert np.isfinite(result.metrics["mae"]).all() and "inputs" not in result.cases[0].manifest


def simulate_promotions(rng, history, horizon, noise):
    """A level that jumps on promoted days; the plan is handed to the forecaster."""
    steps = history + horizon
    promo = rng.random(steps) < 0.2  # planned days
    level = 20 + 15 * promo
    return dict(
        values=level + noise * rng.standard_normal(steps),
        mean=level[history:].astype(float),
        variance=np.full(horizon, noise**2),
        inputs={"promo": promo},
        known_ahead=["promo"],
    )


class PlannedLevel:
    """The mean on days without and with a promotion, forecast from the plan."""

    def fit(self, history, inputs):
        values, promo = history.iloc[:, 0].to_numpy(), inputs["promo"].to_numpy() == 1
        self.levels = values[~promo].mean(), values[promo].mean()

    def predict(self, future_index, inputs):
        return np.where(inputs["promo"].to_numpy() == 1, self.levels[1], self.levels[0])


PROMOTIONS = Pattern(
    key="promotions",
    title="A level with planned promotions",
    aka="sales that jump on promoted days, known in advance",
    predictable="The jump, once the plan is known.",
    unpredictable="The noise around it.",
    simulate=simulate_promotions,
    attainable_by=PlannedLevel(),
)


def test_your_own_pattern_can_hand_inputs_to_the_forecaster_and_its_attainable_model():
    planned = Pipeline(PlannedLevel()).run([PROMOTIONS], instances=4, simulate_attainable=True)
    blind = Pipeline(LastValueForecaster()).run([PROMOTIONS], instances=4)
    planned.assert_passed()
    assert planned.metrics["known_ahead"].eq("promo").all()
    scores = planned.scorecard.table["score"]
    assert scores.iloc[0] > blind.scorecard.table["score"].iloc[0] + 20
    assert np.isfinite(planned.scorecard.table["attainable"]).all()


def test_the_built_in_rows_hand_no_inputs(calls):
    def fit(self, history, inputs):
        CALLS.append(inputs.shape[1])

    Pipeline(_model(fit)()).run(["trend", "seasonal"], instances=1)
    assert calls and set(calls) == {0}


@pytest.mark.parametrize(
    "inputs, known, message",
    [
        ({"promo": np.zeros(5)}, ["promo"], "inputs must have 50 steps"),
        ({"promo": np.zeros(50)}, ["price"], r"known_ahead names \['price'\]"),
        ("copy", ["y"], "inputs column 'y' is a copy of the series 'y'"),
    ],
)
def test_bad_inputs_from_simulate_name_the_pattern(inputs, known, message):
    def simulate_bad(rng, history, horizon, noise):
        values = rng.standard_normal(history + horizon)
        handed = {"y": values} if inputs == "copy" else inputs
        return dict(values=values, mean=np.zeros(horizon), variance=np.ones(horizon), inputs=handed,
                    known_ahead=known)

    bad = Pattern("bad", "Bad", "bad inputs", "nothing", "everything", simulate=simulate_bad)
    with pytest.raises(ValueError, match="pattern 'bad': simulate: " + message):
        Pipeline(LastValueForecaster()).run([bad], instances=1, history_length=40, horizon=10)
