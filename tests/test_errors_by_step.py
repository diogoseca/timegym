"""The error at each step ahead: what each case keeps, the table that pools it, and its plot."""
import json

import matplotlib
import numpy as np
import pandas as pd
import pytest

from timegym import (DriftForecaster, Forecast, LastValueForecaster, Pipeline, Scenario, TestReport,
                     cases_from_series)
from timegym.diagnostics import ErrorsByStep, errors_by_step, evaluate_forecast
from timegym.plotting import plot_errors_by_step

matplotlib.use("Agg")


def point_accuracy(case):
    return next(item for item in case.diagnostics if item.name == "point_accuracy")


def kept(errors):
    return np.array([[float(f"{value:.6g}") for value in series] for series in np.asarray(errors).T])


def test_each_case_keeps_its_errors_and_its_errors_against_the_answer_key_at_each_step():
    case = Scenario("ar1", history_length=30, horizon=5, n_targets=2).generate(seed=3)
    point = np.full((5, 2), 0.25)
    forecast = Forecast(case.task.future_index, point=point, target_names=case.task.target_names)
    evidence = point_accuracy(evaluate_forecast(case, forecast)).evidence
    observed = case.observed.to_numpy()
    assert np.array_equal(evidence["step_errors"], kept(observed - point))  # one list per series
    assert np.array_equal(evidence["answer_key_step_errors"], kept(np.asarray(case.reference.mean) - point))
    assert np.shape(evidence["step_errors"]) == (2, 5)
    assert np.allclose(evidence["step_errors"], (observed - point).T, rtol=1e-5, atol=0)


def test_the_table_pools_every_case_at_each_step():
    run = Pipeline(LastValueForecaster()).run(["random_walk", "trend"], instances=6, keep_data=True)
    errors = np.stack([entry.observed.to_numpy()[:, 0] - entry.forecast.point[:, 0] for entry in run.cases])
    answer = np.stack([np.asarray(entry.reference.mean)[:, 0] - entry.forecast.point[:, 0] for entry in run.cases])
    table = run.errors_by_step().table
    assert table["step"].tolist() == list(range(1, 25))
    assert (table["cases"] == len(run.cases)).all() and (table["group"] == "all cases").all()
    close = dict(rtol=1e-5, atol=1e-9)  # each case keeps six significant digits
    assert np.allclose(table["mae"], np.abs(errors).mean(axis=0), **close)
    assert np.allclose(table["rmse"], np.sqrt((errors**2).mean(axis=0)), **close)
    assert np.allclose(table["mean_error"], errors.mean(axis=0), **close)
    assert np.allclose(table["avoidable_mse"], (answer**2).mean(axis=0), **close)
    for name in ("mae", "rmse", "mean_error", "avoidable_mse"):
        assert (table[f"{name}_low"] <= table[name]).all() and (table[name] <= table[f"{name}_high"]).all()
    # Averaged over the steps, the table gives back the run's own metrics.
    assert np.abs(errors).mean() == pytest.approx(run.metrics["mae"].mean(), rel=1e-5)


def test_it_needs_no_kept_data_and_reads_the_same_after_save_and_load(tmp_path):
    run = Pipeline(DriftForecaster()).run(["trend", "seasonal"], instances=4)
    assert run.kept_data is False
    first = run.errors_by_step(by="pattern")
    path = run.save(tmp_path / "run.json")
    again = TestReport.load(path).errors_by_step(by="pattern")
    pd.testing.assert_frame_equal(first.table, again.table)
    pd.testing.assert_frame_equal(first.per_case, again.per_case)
    assert errors_by_step(run.report).table.equals(run.errors_by_step().table)


def test_a_saved_report_writes_each_list_of_numbers_on_one_line_and_loads_the_same():
    run = Pipeline(LastValueForecaster()).run(["noise"], instances=2)
    text = run.report.to_json()
    lines = text.splitlines()
    at = next(index for index, line in enumerate(lines) if '"step_errors"' in line)
    assert lines[at].strip() == '"step_errors": ['  # one list per series, each on one line
    assert lines[at + 1].strip().startswith("[") and lines[at + 1].count(",") == 23 and lines[at + 2].strip() == "]"
    assert json.loads(text) == json.loads(json.dumps(run.report.to_dict()))
    assert TestReport.from_json(text).to_dict() == run.report.to_dict()


def test_a_report_saved_before_cases_kept_their_errors_still_replays_and_says_why_it_has_no_table():
    run = Pipeline(LastValueForecaster()).run([Scenario("ar1", history_length=24, horizon=3)], seeds=[0, 1])
    payload = run.report.to_dict()
    for case in payload["cases"]:
        for item in case["diagnostics"]:
            if item["name"] == "point_accuracy":
                item["evidence"].pop("step_errors")
                item["evidence"].pop("answer_key_step_errors")
    older = TestReport.from_dict(payload)
    replay = older.replay_case(1).metadata["replay"]
    assert replay["reproduced"] and replay["diagnostics_match"]
    assert TestReport.from_json(run.report.to_json()).replay_case(1).metadata["replay"]["reproduced"]
    with pytest.raises(ValueError, match="2 of the report's 2 cases kept no error at each step"):
        older.errors_by_step()


def test_crashed_cases_and_forecasts_without_a_point_are_left_out_and_counted():
    class CrashesOnTheSecondCall(LastValueForecaster):
        calls = 0

        def fit(self, history):
            type(self).calls += 1
            if type(self).calls == 2:
                raise RuntimeError("no")
            return super().fit(history)

    run = Pipeline(CrashesOnTheSecondCall()).run(["noise"], instances=3)
    steps = run.errors_by_step()
    assert steps.cases == len(run.report.cases) - 1 and steps.skipped == 1
    assert "1 case left out" in str(steps)

    class SamplesOnly:
        def fit(self, history):
            self.last_ = history.to_numpy()[-1]
            return self

        def predict(self, future_index):
            samples = np.broadcast_to(self.last_, (8, len(future_index), len(self.last_)))
            return Forecast(future_index, samples=samples + np.arange(8)[:, None, None])

    with pytest.raises(ValueError, match="gave no point forecast"):
        Pipeline(SamplesOnly()).run(["noise"], instances=2).errors_by_step()


def test_cases_with_different_horizons_count_at_the_steps_they_have():
    scenarios = [Scenario("ar1", history_length=24, horizon=3), Scenario("ar1", history_length=24, horizon=5)]
    table = Pipeline(LastValueForecaster()).run(scenarios, seeds=range(8)).errors_by_step().table
    assert table["cases"].tolist() == [16, 16, 16, 8, 8]


def test_own_data_has_no_answer_key_columns():
    series = pd.DataFrame({"y": np.sin(np.arange(120) / 3)}, index=pd.date_range("2024-01-01", periods=120))
    cases = cases_from_series(series, horizon=4, origins=[60, 70, 80, 90, 100, 110])
    steps = Pipeline(LastValueForecaster()).run(cases=cases).errors_by_step()
    assert "avoidable_mse" not in steps.table and "answer_key_error" not in steps.per_case
    assert "avoidable MSE" not in str(steps)
    assert len(steps.plot().axes) == 3


def test_steps_with_too_few_clusters_have_no_interval_and_the_printout_says_so():
    run = Pipeline(LastValueForecaster()).run(["noise", "trend"], instances=3)
    steps = run.errors_by_step(by="pattern", cluster="seed")
    assert steps.clusters == 3 and steps.units_needed == 6
    assert steps.table["mae_low"].isna().all()
    text = str(steps)
    assert "pattern noise" in text and "pattern trend" in text
    assert "An interval needs at least 6 clusters" in text
    with_cases = run.errors_by_step()
    assert with_cases.table["mae_low"].notna().all()  # 12 cases, each its own unit


def test_by_a_list_of_labels_and_the_same_seed_gives_the_same_intervals():
    run = Pipeline(LastValueForecaster()).run(["random_walk"], instances=8)
    split = run.errors_by_step(by=["pattern", "noise"])
    assert set(split.table["group"]) == {("random_walk", "Low noise"), ("random_walk", "High noise")}
    assert "pattern random_walk, noise High noise" in str(split)
    pd.testing.assert_frame_equal(run.errors_by_step(seed=5).table, run.errors_by_step(seed=5).table)
    assert not run.errors_by_step(seed=5).table["mae_low"].equals(run.errors_by_step(seed=6).table["mae_low"])


def test_the_printout_and_the_plot():
    run = Pipeline(LastValueForecaster()).run(["trend"], instances=6)
    steps = run.errors_by_step()
    assert isinstance(steps, ErrorsByStep)
    lines = str(steps).splitlines()
    assert lines[0] == "Errors by step ahead, from 12 cases, with 95% intervals"
    assert lines[2].split() == ["step", "MAE", "RMSE", "mean", "error", "avoidable", "MSE"]
    assert lines[3].split()[0] == "1" and lines[-1].split()[0] == "24"
    assert repr(steps).startswith("ErrorsByStep(steps 1 to 24; mae ")
    assert len(steps.plot().axes) == 4
    figure = run.errors_by_step(by="noise").plot()
    assert len(figure.axes) == 8 and [sub._suptitle.get_text() for sub in figure.subfigs] == [
        "noise Low noise", "noise High noise"]
    with pytest.raises(TypeError, match="takes the result of timegym.diagnostics.errors_by_step"):
        plot_errors_by_step(run)


def test_it_refuses_what_is_not_a_run_or_a_report():
    with pytest.raises(TypeError, match="run must be a TestReport"):
        errors_by_step([1, 2, 3])
    run = Pipeline(LastValueForecaster()).run(["noise"], instances=2)
    with pytest.raises(ValueError, match="interval_level"):
        run.errors_by_step(interval_level=95)
