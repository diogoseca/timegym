"""A history with empty cells, kept on request for a model that reads them."""
import numpy as np
import pandas as pd
import pytest

from timegym import (DriftForecaster, ForecastTask, GaussianAR1Forecaster, LastValueForecaster, MeanForecaster,
                     Pipeline, SeasonalLastValueForecaster, cases_from_series)
from timegym.metrics import mase, rmsse
from timegym.models import SklearnForecaster
from sklearn.linear_model import Ridge


def gappy_series(empty=(40, 41)):
    days = pd.date_range("2024-01-01", periods=90, freq="D")
    values = pd.Series(np.random.default_rng(3).gamma(2.0, 2.0, len(days)), index=days, name="rain")
    values.iloc[list(empty)] = np.nan
    return values


class MeanOfMeasured:
    def fit(self, history):
        self.mean_ = history.mean().to_numpy()  # pandas skips empty cells
        return self

    def predict(self, future_index):
        return np.tile(self.mean_, (len(future_index), 1))


def test_cases_keep_the_empty_cells_of_their_history_only_when_asked():
    series = gappy_series()
    with pytest.raises(ValueError, match='origin 60: the history has missing .* or pass missing="keep"'):
        cases_from_series(series, origins=[30, 60], horizon=7)
    kept = cases_from_series(series, origins=[30, 60], horizon=7, missing="keep")
    assert [int(case.task.history["rain"].isna().sum()) for case in kept] == [0, 2]
    assert [case.task.missing for case in kept] == ["keep", "keep"]
    pd.testing.assert_series_equal(kept[1].task.history["rain"], series.iloc[:60])
    # The manifest is the same as without the option: nothing new to read.
    plain = cases_from_series(series.fillna(0.0), origins=[30], horizon=7)
    assert set(kept[0].manifest) == set(plain[0].manifest)


def test_the_steps_to_forecast_must_still_be_measured_and_infinite_values_are_refused():
    series = gappy_series()
    with pytest.raises(ValueError, match="origin 35: the steps to forecast have missing"):
        cases_from_series(series, origins=[35], horizon=7, missing="keep")
    infinite = series.copy()
    infinite.iloc[10] = np.inf
    with pytest.raises(ValueError, match='infinite values, which missing="keep" does not keep'):
        cases_from_series(infinite, origins=[30], horizon=7, missing="keep")
    empty_start = gappy_series(empty=range(0, 20))
    with pytest.raises(ValueError, match="origin 15: the history has no value at all for rain"):
        cases_from_series(empty_start, origins=[15], horizon=7, missing="keep")
    with pytest.raises(ValueError, match='missing must be "raise"'):
        cases_from_series(series, origins=[30], horizon=7, missing="fill")


def test_a_task_refuses_empty_cells_unless_it_keeps_them():
    history = pd.DataFrame({"y": [1.0, np.nan, 3.0], "z": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match='history values must be finite; missing="keep"'):
        ForecastTask(history, pd.RangeIndex(3, 5))
    task = ForecastTask(history, pd.RangeIndex(3, 5), missing="keep")
    assert task.history.isna().sum().sum() == 1
    with pytest.raises(ValueError, match="must not be infinite"):
        ForecastTask(history.replace(3.0, np.inf), pd.RangeIndex(3, 5), missing="keep")
    with pytest.raises(ValueError, match="no value at all for y"):
        ForecastTask(history.assign(y=np.nan), pd.RangeIndex(3, 5), missing="keep")
    with pytest.raises(ValueError, match='missing must be "raise" or "keep"'):
        ForecastTask(history, pd.RangeIndex(3, 5), missing="drop")


def test_a_model_of_your_own_reads_the_gaps_and_is_scored_against_what_happened():
    kept = cases_from_series(gappy_series(), origins=[30, 60, 75], horizon=7, missing="keep")
    result = Pipeline(MeanOfMeasured()).run(cases=kept, keep_data=True)
    result.assert_passed()
    for entry in result.cases:
        expected = np.nanmean(entry.case.task.history.to_numpy())
        assert np.allclose(entry.forecast.point, expected)
    assert result.metrics["mase"].notna().all() and result.metrics["mae"].notna().all()
    forecast = Pipeline(MeanOfMeasured()).predict(kept[1].task.history, kept[1].task.future_index, missing="keep")
    assert np.allclose(forecast.point, result.cases[1].forecast.point)
    with pytest.raises(ValueError, match="history values must be finite"):
        Pipeline(MeanOfMeasured()).predict(kept[1].task.history, kept[1].task.future_index)


@pytest.mark.parametrize("model", [LastValueForecaster(), MeanForecaster(), DriftForecaster(),
                                   SeasonalLastValueForecaster(7), LastValueForecaster(intervals=(80,)),
                                   GaussianAR1Forecaster(), Ridge()], ids=lambda model: type(model).__name__)
def test_the_built_in_models_refuse_empty_cells_and_name_the_option(model):
    kept = cases_from_series(gappy_series(), origins=[60], horizon=7, missing="keep")
    result = Pipeline(model).run(cases=kept)
    (finding,) = [item for item in result.report.cases[0].diagnostics if item.name == "model_execution"]
    assert finding.status == "ERROR"
    message = finding.evidence["exception_message"]
    assert '2 empty cells, as cases_from_series(..., missing="keep") leaves them' in message
    assert "needs a value at every step of the history" in message


def test_a_full_history_is_forecast_as_before():
    kept = cases_from_series(gappy_series(), origins=[30], horizon=7, missing="keep")
    plain = cases_from_series(gappy_series(), origins=[30], horizon=7)
    for model in (LastValueForecaster(), SklearnForecaster([Ridge()], window_length=7)):
        first = Pipeline(model).run(cases=kept).metrics
        second = Pipeline(model).run(cases=plain).metrics
        pd.testing.assert_frame_equal(first, second)


def test_mase_and_rmsse_skip_the_empty_cells_of_the_history():
    history = np.array([[1.0], [2.0], [np.nan], [4.0], [6.0]])
    observed, predicted = np.array([[7.0], [9.0]]), np.array([[6.0], [6.0]])
    # Changes between measured neighbours: 2 - 1 and 6 - 4, so the scale is 1.5.
    assert mase(observed, predicted, history) == pytest.approx(np.mean([1, 3]) / 1.5)
    assert rmsse(observed, predicted, history) == pytest.approx(np.sqrt(np.mean([1, 9]) / np.mean([1, 4])))
    full = np.array([[1.0], [2.0], [4.0], [7.0]])
    assert mase(observed, predicted, full) == np.mean([1, 3]) / np.mean(np.abs(np.diff(full[:, 0])))
    with pytest.raises(ValueError, match="only finite numbers or empty cells"):
        mase(observed, predicted, np.array([[1.0], [np.inf], [3.0]]))
    from timegym.metrics import UndefinedMetricError
    with pytest.raises(UndefinedMetricError, match="two measured values 1 step apart"):
        mase(observed, predicted, np.array([[1.0], [np.nan], [3.0]]))
