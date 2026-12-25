# Tasks and forecasts

**In short.** Your model's `fit` receives the past as a pandas DataFrame, one row
per time step and one column per series. Its `predict` receives the time labels
to forecast, which continue where the past ends (after steps 0 to 119, the next
24 are 120 to 143), and returns one value per label: a list, a NumPy array, a
pandas Series or DataFrame, or a `Forecast`. A list or array has no labels of
its own, so TimeGym reads its rows as the requested steps in order and its
columns as the history's series. A Series or DataFrame must be indexed by the
requested labels, and its name or columns must match the history's series or
be left out ([Your own model](../guides/your-own-model.md#what-predict-may-return)). Before scoring, TimeGym runs the output checks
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
named: [Missing values and gaps](#missing-values-and-gaps) shows how to fill
them without letting the future in, and
[Data preparation](data-preparation.md#irregular-readings) how to put readings
taken at irregular times on a regular grid.

You can also build a `Case(task, observed, reference, manifest)` yourself. For
your own data the manifest can be any JSON-safe dictionary: without `kind` the
case is labelled `"case"`, and without `seed` it has none. Only a manifest
written by a TimeGym scenario, the one with `schema_version`, must keep both,
because replay rebuilds the case from it.

## What a model is told besides the history

Some of what you know is one value for a forecast, not one value per step: a
product's category, a store's size, a setting such as a capacity, or the market
regime when the forecast is made. It goes in the case's context, a dictionary
beside the history. A value that changes from step to step, such as a
promotion plan or a weather forecast, is not context: see [Inputs](#inputs).

A model receives the context when its `fit` or `predict` has a parameter
named `context` after its first:

```python
class RegimeModel:
    def fit(self, history, context):
        days = 5 if context["regime"] == "volatile" else 60  # a short memory when markets move fast
        self.level = history.iloc[-days:].mean().item()
        return self

    def predict(self, future_index):
        return [self.level] * len(future_index)
```

A model that needs it when it forecasts can ask in `predict(self,
future_index, context)` instead of keeping a copy from `fit`: both get the
same dictionary. The name matters: TimeGym passes it by that name, so
`context=None` and `*, context` work too. Each call gets its own copy, so a
model may change it. Any other model is called as before, and so are the
built-in models, which ignore the context. That includes a model whose `fit`
takes a second argument for something else, such as `fit(self, history,
exog=None)`: it never receives the context there.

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

In TimeGym 1.16.1 and earlier, `context` meant the history itself. A DataFrame
given as `context=` with no history, in `ForecastTask`, `pipeline.predict` and
`check_shift_equivariance`, is still read as the history, with a warning, and
`task.context` is now the dictionary ([Upgrading](../guides/upgrading.md)).

## Inputs

Some values change from step to step but are not what you forecast: a
promotion plan, a holiday calendar, a weather forecast, or a state you measure
each day, such as whether it rained. They go in an inputs table beside the
history, one column each, on the series' dates; its columns are never forecast
or scored. List in `known_ahead` the columns known for the dates to forecast
before the forecast is made. Every other column stops at the origin, so a
state you only measure cannot show its future by mistake.

```python
days = pd.date_range("2024-01-01", periods=180, freq="D")
rng = np.random.default_rng(2)
promo = pd.Series(rng.random(180) < 0.2, index=days)   # the promotion plan, made in advance
sales = pd.Series(20 + 15 * promo + rng.normal(0, 3, 180), index=days, name="sales")
table = pd.DataFrame({"promo": promo, "raining": rng.random(180) < 0.3})   # raining: measured


class LevelPlusPromotion:
    """The recent level without promotions, plus the lift that promotions gave in the history."""

    def fit(self, history, inputs):            # every column, on the history's dates
        sold, on_promo = history["sales"], inputs["promo"] == 1
        self.level = sold[~on_promo].iloc[-28:].mean()
        self.lift = sold[on_promo].mean() - sold[~on_promo].mean()
        return self

    def predict(self, future_index, inputs):   # the known-ahead columns, on the dates to forecast
        return self.level + self.lift * inputs["promo"].to_numpy()


promo_cases = cases_from_series(
    sales,
    origins=[90, 120, 150],
    horizon=14,
    name="sales",
    inputs=table,
    known_ahead=["promo"],  # raining stops at each origin
)
with_plan = Pipeline(LevelPlusPromotion()).run(cases=promo_cases)
without_plan = Pipeline(LastValueForecaster()).run(cases=promo_cases)
with_plan.metrics["mae"].mean(), without_plan.metrics["mae"].mean()   # 2.4 and 6.9
```

A model asks for the inputs by name, as for the context, in any order with
it: a `fit` with a parameter named `inputs` gets every column on the history's
dates, and a `predict` with one gets the known-ahead columns on the dates to
forecast. A case with no inputs hands a table with the dates and no columns.
Any other model is called as before. The baselines and StatsForecast models ignore inputs; the
scikit-learn route adds the known-ahead values at the step it forecasts, so
`Pipeline(Ridge(), window_length=7)` misses these cases by 2.3 on average,
against 5.0 without the plan.
Values are numbers or True/False, kept as 1 and 0; text goes in as one column
per category, `pd.get_dummies(table, columns=["weather"], dtype=int)`.

Some values depend on when the forecast was made: Friday's weather forecast
issued on Monday is not the one issued on Wednesday. Give one table per
origin, in the same order, each with what was measured up to its origin and
what was forecast from it. For a single forecast, `pipeline.predict(history,
future_index, inputs=table, known_ahead=["promo"])`; for a case you build,
`ForecastTask(history, future_index, inputs=table, known_ahead=[...])`; on the
scorecard, `simulate` may return `inputs` and `known_ahead`
([Scorecards](scorecard.md#your-own-kind-of-series)).

**What TimeGym checks, and what it cannot.** It refuses a missing date, an
empty cell, and a column that copies a series being forecast where the model
would see values from after the origin: the series itself, a known-ahead
column moved by less than the horizon (yesterday's sales), or any column
moved earlier. Each error names the column, the case and the fix. A run
records each case's input names, not their values: `result.metrics` has
`inputs` and `known_ahead` columns, and a saved report keeps them. It cannot
tell whether a known-ahead column holds what was known at each origin: the
plan as it was planned, the weather forecast issued before the origin, not
the weather that happened, which would hand the model the answers. Nor can
it tell whether an input helps: a column that has nothing to do with the
series can still look related over a history. The `unrelated_input` row of
`MORE_PATTERNS` measures what leaning on such an input costs
([More rows by name](scorecard.md#more-rows-by-name)). The
examples [Train station riders](../../examples/station-riders.ipynb) (a
weather table) and [Tomorrow's electricity demand](../../examples/electricity-demand.ipynb)
(a holiday calendar) use inputs on real data.

## Missing values and gaps

A history or future with missing values is refused when the cases are cut,
unless you keep the history's empty cells for a model that reads them (below).
Rows that are absent from the file are not refused there, but the built-in
models need one row for every step, so each of their forecasts then fails
with *Step-based models require a regular history index with a known
frequency*.

Fill the gaps using only values from before them, and forecast only steps that
were measured. Interpolation and a backward fill use values after the gap, so
they let the future into the history. Here four days are absent from a daily
series:

```python
daily = sales.drop(sales.index[[40, 41, 100, 131]])   # four days absent from the file
complete = daily.asfreq("D")                           # one row per day; the absent days are missing
was_missing = complete.isna()
filled = complete.fillna(complete.shift(7)).ffill()    # the same weekday a week earlier, else the day before

horizon = 14
origins = [origin for origin in range(60, len(filled) - horizon + 1, 14)
           if not was_missing.iloc[origin:origin + horizon].any()]   # skip forecasts of filled days
gap_cases = cases_from_series(filled, origins=origins, horizon=horizon, name="sales")
```

Six of the eight possible origins remain: the two whose next 14 days include a
filled day are left out, because a filled value scored as if it had been
measured makes a forecast look better than it is. The
[air quality example](../../examples/air-quality.ipynb) shows by how much on
real data, and
[Irregular readings](data-preparation.md#irregular-readings) covers readings
taken at irregular times rather than days that are missing.

**A model that reads the gaps.** A fill decides for the model what an empty
day means, so a test of the filled series tests the fill too. Some models
forecast from a history with gaps, such as the state-space ARIMA of
statsmodels. `cases_from_series(..., missing="keep")` gives each history its
empty cells as they are; the steps to forecast must still be measured, so
the same origins apply. The built-in models need a value at every step and
refuse such a history with a message that names the option, and a metric
that reads the history, such as MASE, skips the empty cells:

```python
import numpy as np
from timegym import Pipeline


class RecentMeasured:
    """The average of the last 28 days, skipping the days that were not measured."""

    def fit(self, history):
        self.level_ = history.iloc[-28:].mean().to_numpy()   # pandas' mean skips empty cells
        return self

    def predict(self, future_index):
        return np.tile(self.level_, (len(future_index), 1))


kept_cases = cases_from_series(complete, origins=origins, horizon=horizon, name="sales", missing="keep")
kept_result = Pipeline(RecentMeasured()).run(cases=kept_cases)
```

## Signatures

::: timegym.ForecastTask

::: timegym.Forecast

::: timegym.cases_from_series
