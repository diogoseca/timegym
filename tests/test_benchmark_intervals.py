"""The four textbook benchmarks' prediction intervals (Hyndman and Athanasopoulos, FPP3 section 5.5)."""
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from timegym import (DriftForecaster, LastValueForecaster, MeanForecaster, Pipeline,
                     SeasonalLastValueForecaster, SeasonalMeanForecaster)

HISTORY = pd.DataFrame({"y": [1.0, 2.0, 4.0, 7.0]})
STEPS = np.arange(1, 4)
Z90 = NormalDist().inv_cdf(0.9)


@pytest.mark.parametrize("model, sd", [
    # Mean: errors -2.5, -1.5, 0.5, 3.5 around 3.5; 21 / (4 - 1) = 7, times 1 + 1/4 at every step.
    (MeanForecaster(intervals=(80,)), np.sqrt(7 * 1.25) * np.ones(3)),
    # Last value: changes 1, 2, 3; 14 / 3, times the steps ahead.
    (LastValueForecaster(intervals=(80,)), np.sqrt(14 / 3 * STEPS)),
    # Drift: changes less their average 2 are -1, 0, 1; 2 / (3 - 1) = 1, times h (1 + h / 3).
    (DriftForecaster(intervals=(80,)), np.sqrt(STEPS * (1 + STEPS / 3))),
    # Seasonal last value, period 2: changes over a cycle 3 and 5; 34 / 2, times the whole cycles before + 1.
    (SeasonalLastValueForecaster(2, intervals=(80,)), np.sqrt(17 * np.array([1, 1, 2]))),
])
def test_the_book_formulas_on_a_small_history(model, sd):
    forecast = model.fit(HISTORY).predict(pd.RangeIndex(4, 7))
    assert forecast.levels == (0.1, 0.9)
    np.testing.assert_allclose(forecast.quantiles[:, 0, 1] - forecast.point[:, 0], Z90 * sd)
    np.testing.assert_allclose(forecast.point[:, 0] - forecast.quantiles[:, 0, 0], Z90 * sd)


def test_two_widths_give_four_quantiles_and_each_series_its_own_spread():
    history = pd.DataFrame({"a": np.arange(10.0) ** 1.5, "b": np.sin(np.arange(10.0)) * 50})
    forecast = LastValueForecaster(intervals=(95, 80)).fit(history).predict(pd.RangeIndex(10, 14))
    assert forecast.levels == (0.025, 0.1, 0.9, 0.975) and forecast.quantiles.shape == (4, 2, 4)
    assert np.all(np.diff(forecast.quantiles, axis=2) > 0)
    spread = forecast.quantiles[0, :, 3] - forecast.point[0]
    assert spread[1] > 5 * spread[0]


def _generated(kind, rng, n):
    if kind == "noise":
        return rng.normal(size=n)
    if kind == "walk":
        return np.cumsum(rng.normal(size=n))
    if kind == "drift":
        return np.cumsum(0.3 + rng.normal(size=n))
    y = np.zeros(n)
    y[:12] = 3 * rng.normal(size=12)
    for t in range(12, n):
        y[t] = y[t - 12] + rng.normal()
    return y


@pytest.mark.parametrize("kind, model", [
    ("noise", MeanForecaster(intervals=(80,))),
    ("walk", LastValueForecaster(intervals=(80,))),
    ("drift", DriftForecaster(intervals=(80,))),
    ("seasonal walk", SeasonalLastValueForecaster(12, intervals=(80,))),
])
def test_where_its_own_model_holds_each_interval_holds_about_its_share(kind, model):
    rng, inside = np.random.default_rng(7), []
    for _ in range(400):
        y = _generated(kind, rng, 84)
        forecast = model.clone_unfitted().fit(pd.DataFrame({"y": y[:60]})).predict(pd.RangeIndex(60, 84))
        inside.append((y[60:] >= forecast.quantiles[:, 0, 0]) & (y[60:] <= forecast.quantiles[:, 0, 1]))
    assert abs(np.mean(inside) - 0.8) < 0.03


def test_without_intervals_nothing_changes():
    for model in (MeanForecaster(), LastValueForecaster(), DriftForecaster(), SeasonalLastValueForecaster(2),
                  LastValueForecaster(intervals=())):
        assert model.intervals is None and "intervals" not in model.params()
        assert model.fit(HISTORY).predict(pd.RangeIndex(4, 6)).quantiles is None
    assert Pipeline(LastValueForecaster()).to_config()["model"]["parameters"] == {}
    assert not hasattr(SeasonalMeanForecaster(2), "_spread")


def test_the_settings_are_kept_in_copies_titles_and_replay():
    model = SeasonalLastValueForecaster(12, intervals=(80, 95))
    assert model.params() == {"period": 12, "intervals": (80, 95)}
    assert model.clone_unfitted().params() == model.params()
    run = Pipeline(model).run(["seasonal"], instances=2)
    run.assert_passed()
    assert run.scorecard.title == "SeasonalLastValueForecaster(period=12, intervals=(80, 95))"
    config = Pipeline(model).to_config()
    assert config["replayable"] and config["model"]["parameters"] == {"period": 12, "intervals": [80, 95]}
    assert Pipeline.from_config(config).model.params() == model.params()
    old = {**config, "model": {**config["model"], "parameters": {"period": 12}}}
    assert Pipeline.from_config(old).model.intervals is None


def test_a_history_too_short_for_the_spread_is_refused():
    with pytest.raises(ValueError, match="DriftForecaster needs at least 3 rows of history to estimate"):
        DriftForecaster(intervals=(80,)).fit(HISTORY.iloc[:2])
    with pytest.raises(ValueError, match="needs at least 3 rows"):
        SeasonalLastValueForecaster(2, intervals=(80,)).fit(HISTORY.iloc[:2])
    DriftForecaster().fit(HISTORY.iloc[:2])  # the point forecast alone needs two


@pytest.mark.parametrize("bad", [(0,), (100,), (80, 80), "80"])
def test_bad_widths_are_refused(bad):
    with pytest.raises((TypeError, ValueError), match="such as \\(80, 95\\)"):
        MeanForecaster(intervals=bad)
