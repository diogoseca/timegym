# Tasks and forecasts

**In short.** Your model's `fit` receives the past as a pandas DataFrame, one row
per time step and one column per series. Its `predict` receives the time labels
to forecast, which continue where the past ends (after steps 0 to 119, the next
12 are 120 to 131), and returns one value per label: a list, a NumPy array, a
pandas Series or DataFrame, or a `Forecast`. A list or array has no labels of
its own, so TimeGym reads its rows as the requested steps in order and its
columns as the history's series. Before scoring, TimeGym runs the output checks
(the *forecast contract*): right dates, right series in the right order, the
right shape, no NaN or infinity, and quantiles that do not cross. A forecast
that fails one fails the test with a named reason and is not scored.

`ForecastTask(history, future_index, context={})` validates a finite pandas
DataFrame, unique ordered target names, increasing unique time labels, and a
future index after the history. The history, and the
[context](#what-a-model-is-told-besides-the-history) when a model asks for it, are
all that ordinary models may use to fit. Future targets and privileged reference
parameters remain with the evaluator.

`Forecast(index, point=None, quantiles=None, levels=(), samples=None,
target_names=None)` accepts unvalidated outputs so failures can be reported.
`target_names=None` means the task's series, in order, so a model only names
them when it wants that order checked. Call `forecast.validate(task)` to obtain
stable code/message dictionaries.

```python
from timegym import Forecast

class RepeatLast:
    def fit(self, history):
        self.last = history.iloc[-1]   # the last row seen
        return self

    def predict(self, future_index):
        return Forecast(future_index, [self.last] * len(future_index))
```

When a model's output reaches the pipeline, a one-dimensional `point` for a
single series is read as one value per step. Outside the pipeline,
`validate` still reports it as `point_shape`.

| Output | Shape | Meaning |
| --- | --- | --- |
| point | H × D | Predictive mean |
| quantiles | H × D × Q | Marginal quantiles at strictly increasing levels in (0,1) |
| samples | S × H × D | Complete joint trajectories, preserving horizon/target pairing |

At least one output is required. Missing output types receive `UNSUPPORTED` when
an evaluation needs them. Shapes, finite values, index alignment, target order and
quantile monotonicity are checked before any score is calculated.

## Your own data

`cases_from_series(series, origins, horizon, *, name="series", context=None,
manifest=None)` cuts one series, or a table of series, into cases that end their history at
different times. `series` is a pandas Series or a DataFrame with one column per
series and an increasing, unique index; an unnamed Series is named `name`.
Each entry of `origins` says where one history ends:

- a whole number is the number of rows of history: `60` keeps the first 60 rows;
- a number between 0 and 1 is a share of the rows, rounded: `0.75` keeps three quarters;
- anything else is an index label, and the history holds every row at or before
  it: `"2024-04-10"` on a daily index ends the history on 10 April.

`horizon` is the number of rows to forecast after each origin, or `"rest"` for
every row that follows. Each case's history stops at its origin, and the rows
after it are kept as what actually happened (`case.observed`), so no forecast
sees the future it is scored on. The cases have no answer key
(`reference=None`), so they are scored against what happened, and the checks
that need a key say `UNSUPPORTED`.

```python
import numpy as np
import pandas as pd
from timegym import LastValueForecaster, Pipeline, cases_from_series

days = pd.date_range("2024-01-01", periods=120, freq="D")
rain = pd.Series(np.random.default_rng(0).gamma(2.0, 2.0, 120), index=days, name="rain_mm")
cases = cases_from_series(rain, origins=[60, 80, 100], horizon=7, name="rain")
result = Pipeline(LastValueForecaster()).run(cases=cases)
```

Each case's manifest records `kind` (`name`), `seed` (`None`), `origin` (the
last history label, as text), `history_length`, `horizon`, `target_names` and
`series_sha256`, a SHA-256 fingerprint of the whole series: its column names,
its index labels as text and its values as 64-bit floats. Two cases cut from
the same data have the same fingerprint. The keys of `manifest` are added to
every case, for example `{"station": "north"}`, and must not reuse those
names. The model never sees the manifest; what it should be told goes in
`context` ([below](#what-a-model-is-told-besides-the-history)). Missing or
infinite values in a case's history or future are refused, with the origin
named; [Data preparation](data-preparation.md#irregular-readings) shows how to
put irregular readings on a regular grid first.

You can also build a `Case(task, observed, reference, manifest)` yourself. For
your own data the manifest can be any JSON-safe dictionary: without `kind` the
case is labelled `"case"`, and without `seed` it has none. Only a manifest
written by a TimeGym scenario, the one with `schema_version`, must keep both,
because replay rebuilds the case from it.

## What a model is told besides the history

Some of what you know is one value for a forecast, not one value per step: a
product's category, a store's size, a setting such as a capacity, or the market
regime when the forecast is made. It goes in the case's context, a dictionary
beside the history. A value that changes from step to step belongs in the
history, but every column of the history is a series the model must forecast
and is scored on, and it must be a number.

A model receives the context when its `fit` has a parameter named `context`
after the history:

```python
class RegimeModel:
    def fit(self, history, context):
        days = 5 if context["regime"] == "volatile" else 60  # a short memory when markets move fast
        self.level = history.iloc[-days:].mean().item()
        return self

    def predict(self, future_index):
        return [self.level] * len(future_index)
```

The name matters: TimeGym looks for `context` and passes it by that name, so
`fit(self, history, context=None)` and `fit(self, history, *, context)` work
too. Each case gets its own copy, so a model may change it. Any other model is
fitted on the history alone, as before, and so are the built-in models, which
ignore the context. That includes a model whose `fit` takes a second argument
for something else, such as `fit(self, history, exog=None)`: it never receives
the context there.

Give each case its context when you cut your series: one dictionary for every
case, or a list with one per origin, in the same order.

```python
dates = pd.bdate_range("2019-01-01", "2022-12-30")
steps = np.random.default_rng(1).standard_normal(len(dates))
prices = pd.Series(100 + steps.cumsum(), index=dates, name="close")
regime_cases = cases_from_series(
    prices,
    origins=["2020-03-31", "2021-06-30"],
    horizon=20,
    context=[{"regime": "volatile"}, {"regime": "calm"}],  # one per origin
)
by_regime = Pipeline(RegimeModel()).run(cases=regime_cases)
by_regime.metrics.groupby("regime")["mae"].mean()  # the errors in each regime
```

For a single forecast, `pipeline.predict(history, future_index,
context={"regime": "calm"})`. For a case you build,
`ForecastTask(history, future_index, context={...})`. For a kind of series on
the scorecard, `simulate` may return a `context`
([Scorecards](scorecard.md#your-own-kind-of-series)); the scorecard's built-in
rows tell the model nothing.

The keys are text and the values text, numbers, True/False, None, or lists and
dictionaries of those, so a saved report can hold them. NumPy numbers become
plain numbers, and an array goes in as a list (`.tolist()`). A run records each
case's context with its result: `result.metrics` has one column per key (a key
named like another column is shown as `context.<key>`), a saved report keeps
it, and `by_regime.compare(baseline, metric="mae", by="regime")` compares the
regimes one by one. The manifest is different: notes for you that the model
never sees.

**Which models it can help.** TimeGym fits a fresh model for every case, on
that case's history alone. Within one history the context is the same on every
row, so a regressor fitted there cannot learn what it means, which is why the
scikit-learn route leaves it out. It helps a model that already knows what to
do with it: a rule (a season length, a capacity, a shorter memory in a volatile
market), a model trained beforehand on many series, where such a value tells
the series apart, or a model that holds a table and looks up the store it is
told. Like any data you prepare, a context can leak the future: a regime label
decided with hindsight tells the model how the period went.

Before 1.16.1 `context` was the history's name, and 1.16.1 still read it so,
with a warning. Given a DataFrame and no history, `ForecastTask(context=...)`, `pipeline.predict(context=...)` and
`check_shift_equivariance(..., context=...)` still read it as the history, with
a warning. `task.context` is now the dictionary.

## Signatures

::: timegym.ForecastTask

::: timegym.Forecast

::: timegym.cases_from_series
