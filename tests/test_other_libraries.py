"""Models from other forecasting libraries: StatsForecast's go in as they are, sktime's and Darts' are refused with a way out."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from timegym import Pipeline, Scenario
from timegym.models import _StatsForecastModel, _fresh_from, _interval_widths, _range_levels

ROOT = Path(__file__).resolve().parents[1]


class LineWithRanges:
    """Shaped like a StatsForecast model: ``forecast(y, h, level)`` returns the mean and lo-/hi- ranges."""

    def __init__(self, width=1.0):
        self.width, self.calls = width, 0

    def forecast(self, y, h, X=None, X_future=None, level=None, fitted=False):
        self.calls += 1
        slope = (y[-1] - y[0]) / (len(y) - 1)
        mean = y[-1] + slope * np.arange(1, h + 1)
        output = {"mean": mean}
        for lv in level or []:
            output[f"lo-{lv}"] = mean - self.width * lv / 100
            output[f"hi-{lv}"] = mean + self.width * lv / 100
        return output


class MeanOnly(LineWithRanges):
    """Refuses ``level`` as CrostonClassic does when it was not built with prediction_intervals."""

    def forecast(self, y, h, X=None, X_future=None, level=None, fitted=False):
        if level:
            raise Exception("You have to instantiate the class with `prediction_intervals` to calculate them")
        return super().forecast(y, h)


LineWithRanges.__module__ = MeanOnly.__module__ = "statsforecast.models"


def test_a_statsforecast_model_goes_in_as_it_is():
    model = LineWithRanges()
    case = Scenario("trend", parameters={"sigma": 0, "slope": 2}).generate()
    forecast = Pipeline(model).predict(case.task.history, case.task.future_index)
    assert forecast.validate(case.task) == []
    np.testing.assert_allclose(forecast.point, case.reference.mean, atol=1e-8)
    assert forecast.levels == (0.025, 0.1, 0.9, 0.975)
    width = forecast.quantiles[:, 0, :] - forecast.point
    np.testing.assert_allclose(width, np.tile([-0.95, -0.8, 0.8, 0.95], (len(width), 1)))
    assert model.calls == 0  # the model given is never used, only copies of it


def test_a_run_checks_the_ranges_and_names_the_model():
    run = Pipeline(LineWithRanges()).run(["trend"], instances=2)
    run.assert_passed()
    assert run.metadata["model"] == "LineWithRanges"
    assert run.scorecard.title == "LineWithRanges"
    assert run.metrics["interval_coverage"].notna().all()


def test_a_model_without_ranges_gives_its_mean_alone():
    case = Scenario("trend").generate()
    forecast = Pipeline(MeanOnly()).predict(case.task.history, case.task.future_index)
    assert forecast.validate(case.task) == [] and forecast.quantiles is None


def test_each_series_is_forecast_on_its_own():
    history = pd.DataFrame({"a": np.arange(10.0), "b": 100 - 2 * np.arange(10.0)})
    forecast = _StatsForecastModel(LineWithRanges()).fit(history).predict(pd.RangeIndex(10, 13))
    np.testing.assert_allclose(forecast.point, [[10, 80], [11, 78], [12, 76]])
    assert forecast.quantiles.shape == (3, 2, 4) and forecast.target_names == ("a", "b")


def test_classes_and_fresh_copies_are_wrapped():
    assert isinstance(_fresh_from(LineWithRanges), _StatsForecastModel)
    model = LineWithRanges(width=3.0)
    first, second = _fresh_from(model), _fresh_from(model)
    assert first.model is not model and first.model is not second.model and first.model.width == 3.0
    assert first.clone_unfitted().model is not first.model


def test_the_dates_must_continue_the_history():
    history = pd.DataFrame({"y": np.arange(10.0)})
    model = _StatsForecastModel(LineWithRanges()).fit(history)
    with pytest.raises(ValueError, match="consecutive future labels"):
        model.predict(pd.RangeIndex(11, 14))


def test_interval_widths():
    assert _interval_widths((95, 80)) == (80, 95) and _interval_widths(()) == ()
    assert _range_levels((80, 95)) == (0.025, 0.1, 0.9, 0.975)
    assert _range_levels((50,)) == (0.25, 0.75)
    for bad in [(0,), (100,), (80, 80), (True,), (float("nan"),)]:
        with pytest.raises(ValueError, match="between 0 and 100"):
            _interval_widths(bad)
    with pytest.raises(TypeError, match="such as"):
        _interval_widths("80")


@pytest.mark.parametrize("module, library", [("sktime.forecasting.theta", "sktime"),
                                             ("darts.models.forecasting.theta", "Darts")])
def test_sktime_and_darts_models_are_refused_with_a_way_out(module, library):
    Theta = type("Theta", (), {"__module__": module, "fit": lambda self, y: self,
                               "predict": lambda self, fh: None})
    for model in (Theta(), Theta):
        with pytest.raises(TypeError) as refused:
            Pipeline(model)
        message = str(refused.value)
        assert message.startswith(f"Theta comes from {library}, whose ")
        assert "fit(history)" in message and "predict(future_index)" in message
    url = message.split("; ")[-1].split(" ")[0]
    page, anchor = url.split("/docs/guides/")[1].split("/#")
    guide = (ROOT / "docs" / "guides" / f"{page}.md").read_text(encoding="utf-8")
    assert "\n## sktime, Darts and other libraries\n" in guide and anchor == "sktime-darts-and-other-libraries"


def test_real_statsforecast_models():
    models = pytest.importorskip("statsforecast.models")
    run = Pipeline(models.AutoETS(season_length=12)).run(["seasonal"], instances=2, keep_data=True)
    run.assert_passed()
    forecast = run.cases[0].forecast
    assert forecast.levels == (0.025, 0.1, 0.9, 0.975) and forecast.quantiles.shape == (24, 1, 4)
    case = Scenario("white_noise").generate()
    croston = Pipeline(models.CrostonClassic()).predict(case.task.history.abs(), case.task.future_index)
    assert croston.quantiles is None and croston.point.shape == (len(case.task.future_index), 1)
