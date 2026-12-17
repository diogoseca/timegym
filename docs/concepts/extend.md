# Extend TimeGym

When TimeGym lacks the exact tool you need, you can usually plug in your own.
This page lists every place that takes your own code or data, each with a short
example and a link to its full description. The examples run in order, as one
script.

| To bring your own | Write or call | Full description |
| --- | --- | --- |
| Model | an object with `fit(history)` and `predict(future_index)` | [Your own model](../guides/your-own-model.md) |
| scikit-learn regressor | `Pipeline(Ridge(), window_length=12)` | [Models and reductions](../api/models.md) |
| StatsForecast model, such as ETS, ARIMA or Theta | `Pipeline(AutoETS(season_length=12))`; a short class for statsmodels, sktime or Darts | [Classic forecasting methods](../guides/classic-methods.md) |
| Target transform | an object with `clone_unfitted()`, `fit_transform(history)` and `inverse_transform(forecast)` | [Data preparation](../api/data-preparation.md#reversible-target-transforms) |
| Data | `cases_from_series(series, origins, horizon)` or `Case(...)`, then `pipeline.run(cases=...)` | [Your own data](../guides/your-own-data.md) |
| Data with missing values or gaps | a fill that uses only earlier values, before `cases_from_series`, or `missing="keep"` for a model that reads them | [Tasks and forecasts](../api/tasks-and-forecasts.md#missing-values-and-gaps) |
| What a model is told besides the history | `fit(self, history, context)`, with `cases_from_series(..., context=...)` | [Tasks and forecasts](../api/tasks-and-forecasts.md#what-a-model-is-told-besides-the-history) |
| Values that change from step to step, such as a promotion plan | `fit(self, history, inputs)` and `predict(self, future_index, inputs)`, with `cases_from_series(..., inputs=table, known_ahead=[...])` | [Tasks and forecasts](../api/tasks-and-forecasts.md#inputs) |
| Forecasts made elsewhere | `ForecastRun.from_forecasts(cases, forecasts)` | [Pipeline and reports](../api/pipeline.md) |
| Metric | a function whose argument names say what it needs, passed with `metrics=` | [Metrics and diagnostics](../api/diagnostics.md#your-own-metrics) |
| Output check | `within(lower, upper)`, or a function that returns True or a message, passed with `checks=` | [Metrics and diagnostics](../api/diagnostics.md#your-own-output-checks) |
| Answer key from a curve you know | `Reference.from_function(curve, dates, covariance=...)` | [Scenarios and references](../api/scenarios.md) |
| Kind of series, with its answer key | an object with `kind` and `generate(seed)` that returns a `Case` | this page |
| Kind of series on the scorecard | a `Pattern` whose `simulate(rng, history, horizon, noise)` returns a series with its true mean and variance, passed to `pipeline.run([...])` | [Scorecards](../api/scorecard.md#your-own-kind-of-series) |

<a id="your-model"></a>

## Your own model

A model is any object with two methods. `fit(history)` gets the history, a
DataFrame with one column per series. `predict(future_index)` gets the dates to
forecast and returns one value per date: a list, a NumPy array, a pandas Series
or DataFrame, or a `Forecast`. TimeGym fits a fresh copy for every case, so
nothing learned on one case leaks into the next.

```python
import numpy as np
import pandas as pd
from timegym import Pipeline


class RepeatLast:
    def fit(self, history):
        self.last = history.iloc[-1].to_numpy()   # the last row seen
        return self

    def predict(self, future_index):
        return np.tile(self.last, (len(future_index), 1))


result = Pipeline(RepeatLast()).run()
result.scorecard.plot()   # what it gets right and wrong, kind by kind
```

[Your own model](../guides/your-own-model.md) says what `predict` may return
and how to wrap a forecast function, and
[Write and test a custom model](../../tutorials/02_custom_model.ipynb) adds
quantiles, several series and a model with settings.

## A scikit-learn regressor

A regressor learns to predict each value from the `window_length` values before
it. Pass it as a list of steps that ends in the regressor, with preprocessing
steps in front of it; each is fitted on the history of each case only. A
pipeline you already made with scikit-learn's `make_pipeline` can be passed as
it is.

```python
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

result = Pipeline([StandardScaler(), Ridge()], window_length=12).run()
```

## A target transform

A transform changes the scale the model learns on, then turns the forecast
back. TimeGym fits a fresh copy on each history. This one divides counts by 100
before fitting and multiplies every part of the forecast back:

```python
from dataclasses import replace


class PerHundred:
    def clone_unfitted(self):
        return PerHundred()

    def fit_transform(self, history):
        return history / 100

    def inverse_transform(self, forecast):
        def back(values):
            return None if values is None else np.asarray(values) * 100
        return replace(forecast, point=back(forecast.point),
                       quantiles=back(forecast.quantiles), samples=back(forecast.samples))


result = Pipeline(RepeatLast(), target_transform=PerHundred()).run()
```

## Your own data

Cut a series into cases that end their history at different times, then test
any model on them. There is no answer key for your own data, so each forecast is
scored against what happened, and the run has no scorecard.

```python
from timegym import LastValueForecaster, cases_from_series

days = pd.date_range("2024-01-01", periods=120, freq="D")
rain = pd.Series(np.random.default_rng(0).gamma(2.0, 2.0, 120), index=days, name="rain_mm")
cases = cases_from_series(rain, origins=[60, 80, 100], horizon=7, name="rain")
result = Pipeline(LastValueForecaster()).run(cases=cases)
```

A series with missing values or missing days needs filling first, using
only earlier values, unless your model reads a history with gaps and you pass
`missing="keep"` ([Missing values and gaps](../api/tasks-and-forecasts.md#missing-values-and-gaps)).
To prepare readings taken at irregular times, see
[Irregular readings](../api/data-preparation.md#irregular-readings).

## What a model is told besides the history

What is one value for a forecast rather than one per step, such as a category,
a setting or the season, goes in the case's context: a dictionary beside the
history. A model gets it when its `fit` or `predict` has a parameter named
`context`; the built-in models ignore it.

```python
class SeasonAware:
    def fit(self, history, context):
        days = 3 if context["season"] == "wet" else 30  # rain comes in spells in the wet season
        self.level = history.iloc[-days:].mean().item()
        return self

    def predict(self, future_index):
        return [self.level] * len(future_index)


seasons = cases_from_series(
    rain,
    origins=[60, 80, 100],
    horizon=7,
    name="rain",
    context=[{"season": "dry"}, {"season": "wet"}, {"season": "wet"}],  # one per origin
)
by_season = Pipeline(SeasonAware()).run(cases=seasons)
by_season.metrics.groupby("season")["mae"].mean()
```

[What a model is told besides the history](../api/tasks-and-forecasts.md#what-a-model-is-told-besides-the-history)
says what a context may hold and which models it can help.

## Inputs

A value for each step that is not forecast, such as a promotion plan, a
weather forecast or a state you measure each day, goes in an inputs table on
the series' dates. A model gets every column on the history's dates in `fit`,
and the columns listed as `known_ahead` on the dates to forecast in `predict`;
the others stop at the origin.

```python
class LevelWithBoost:
    def fit(self, history, inputs):
        boosted = inputs["boost"] == 1
        self.level = history.iloc[:, 0][~boosted].mean()
        self.lift = history.iloc[:, 0][boosted].mean() - self.level
        return self

    def predict(self, future_index, inputs):
        return self.level + self.lift * inputs["boost"].to_numpy()


boost = (np.arange(len(rain)) % 10 == 0)  # planned: every tenth day
boosted = cases_from_series(rain + 5 * boost, origins=[60, 80, 100], horizon=7, name="rain",
                            inputs=pd.DataFrame({"boost": boost}, index=rain.index),
                            known_ahead=["boost"])
Pipeline(LevelWithBoost()).run(cases=boosted).metrics[["inputs", "mae"]]
```

The table must hold only what was known when each forecast was made: TimeGym
refuses what it can see is wrong, such as a copy of the series, but cannot
tell a weather forecast from the weather that happened.
[Inputs](../api/tasks-and-forecasts.md#inputs) says what it checks and how to
give one table per origin.

## Forecasts made elsewhere

Forecasts from a model TimeGym cannot run, made earlier or by another program,
get the same checks and metrics. Pass one per case, in order; `None` marks a case
with no forecast.

```python
from timegym import ForecastRun

made_elsewhere = [np.full(7, case.task.history.iloc[-1, 0]) for case in cases]
run = ForecastRun.from_forecasts(cases, made_elsewhere, name="weather service")
run.report.assert_passed()
```

## Your own metrics

Every report records the same metrics. Ask for more with `metrics=`: names of
functions in `timegym.metrics`, such as `"brier"` for yes/no outcomes, or
functions of your own. A metric says what it needs by its argument names:
`observed`, `predicted`, `quantiles`, `levels`, `samples` and `history`. Each
value lands in `case.metrics` under its name.

```python
from functools import partial

from timegym.metrics import log_loss


def within_10_percent(observed, predicted):
    """Share of forecasts within 10% of what happened; higher is better."""
    return float(np.mean(np.abs(predicted - observed) <= 0.1 * np.abs(observed)))


result = Pipeline(LastValueForecaster()).run(cases=cases, metrics=["rmse", within_10_percent])
rainy = cases_from_series((rain > 4).astype(float), origins=[60, 80, 100], horizon=7, name="rainy day")
result = Pipeline(LastValueForecaster()).run(
    cases=rainy, metrics={"brier": "brier", "log_loss": partial(log_loss, eps=1e-6)})
```

Settings go through a dictionary that names each metric, as for `log_loss`
above. Replay computes again the metrics from `timegym.metrics`; your own
functions cannot be rebuilt from a saved report, so replay leaves them out and
says so.

## Your own output checks

The built-in output checks know nothing about your data: rainfall below 0 mm
passes them. Add checks of your own with `checks=`. `within(lower, upper)`
checks that every value stays in a range, and `None` leaves a side open. Any
function works too: it asks for its inputs by argument name, as a metric does,
plus `target_names`, and returns `True` or a message saying what is wrong. Its
title is the first line of its docstring.

```python
from timegym import GaussianAR1Forecaster
from timegym.checks import within


def below_record(predicted, history):
    """Point forecast no wetter than the wettest day so far."""
    record = history.max()
    return bool(np.all(predicted <= record)) or f"forecasts {predicted.max():.1f} mm, above the record {record:.1f} mm"


checked = Pipeline(GaussianAR1Forecaster()).run(cases=cases, checks=[within(0, None), below_record])
checked.checks[-2:]  # some sample paths dip below 0 mm, so within fails; the point forecast stays below the record
```

A failed check makes `assert_passed` raise, like the built-in ones, and a saved
report keeps each check's title, so it loads without your code. Replay runs
`within` again; your own functions cannot be rebuilt from a saved report, so
replay leaves them out and says so.

## An answer key from a curve you know

When you know the truth from outside the data, for example a curve you chose
plus noise you add yourself, give the case an answer key. The covariance says
how far the series may stray from the curve.

```python
from timegym import Reference

dates = pd.RangeIndex(48, 60)
key = Reference.from_function(lambda index: (2.0 + 0.1 * index.to_numpy())[:, None], dates,
                              covariance=0.25 * np.eye(len(dates)))
```

## A kind of series, with its answer key

`pipeline.run` accepts any object with a `kind` and a `generate(seed)` method
that returns a `Case`, next to TimeGym's own scenarios. Put `kind` and `seed` in
the manifest, so the report can name each case.

```python
from timegym import Case, ForecastTask


class NoisyLine:
    """A straight line, 2 + 0.1 per step, plus noise with standard deviation 0.5."""

    kind = "noisy_line"

    def generate(self, seed=None):
        steps = pd.RangeIndex(0, 60)
        line = 2.0 + 0.1 * steps.to_numpy()
        noise = np.random.default_rng(seed).normal(0.0, 0.5, len(steps))
        values = pd.DataFrame({"y": line + noise}, index=steps)
        history, future = values.iloc[:48], values.iloc[48:]
        key = Reference.from_function(lambda index: (2.0 + 0.1 * index.to_numpy())[:, None],
                                      future.index, covariance=0.25 * np.eye(len(future)))
        return Case(ForecastTask(history, future.index), future, key,
                    {"kind": self.kind, "seed": seed})


result = Pipeline(RepeatLast()).run([NoisyLine()], seeds=[0, 1, 2])
```

With an answer key, the report has the error against it
(`avoidable_mse`), which separates a weak model from an unlucky one, and
`result.scorecard` has a row for the new kind of series.
Replay rebuilds only TimeGym's own scenarios, so keep this code with the
report. To put a kind of series on the scorecard, give a `Pattern` a function
that simulates one series and returns its true mean and variance, or a `build`
that returns such an object
([Your own kind of series](../api/scorecard.md#your-own-kind-of-series)).
