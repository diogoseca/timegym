# Your own data

The scorecard needs an answer key, which TimeGym has only for the series it
generates. On your own data, TimeGym runs a backtest instead: it cuts your
series at several points in time, asks your model to forecast what came next,
and scores each forecast against what happened, with the same output checks
as on its own series. There is no scorecard, but you get every error, every
check and a fair comparison between models.

## Cut your series into cases

`cases_from_series` cuts one series, or a DataFrame of several, into cases.
Each origin ends a history; the `horizon` rows after it are what the model
must forecast. A whole number as an origin is the number of rows of history:

```python
import numpy as np
import pandas as pd
from timegym import LastValueForecaster, Pipeline, SeasonalLastValueForecaster, cases_from_series

days = pd.date_range("2024-01-01", periods=182, freq="D")
weekly = np.tile([0.0, 2, 2, 3, 5, 9, 4], 26)   # a weekly cycle in sales
sales = pd.Series(20 + weekly + np.random.default_rng(0).normal(0, 2, 182), index=days, name="sales")
cases = cases_from_series(sales, origins=range(98, 169, 14), horizon=14, name="sales")
```

That is six cases: histories of 98, 112, ..., 168 days, each followed by 14
days to forecast. The model sees only the history; the days after it are kept
for scoring.

## Test a model on them

Pass the cases with `cases=`:

```python
result = Pipeline(SeasonalLastValueForecaster(period=7)).run(cases=cases)
result.assert_passed()                    # every forecast well-formed, no crash
result.metrics[["origin", "mae"]]
```

```text
          origin   mae
case
0     2024-04-07  2.69
1     2024-04-21  2.34
2     2024-05-05  2.41
3     2024-05-19  2.48
4     2024-06-02  1.64
5     2024-06-16  2.41
```

`result.metrics` has one row per case, with the error against what happened
(`mae`, `mse` and `mase`). `result.scorecard` raises an error that says why
there is none. On these cases the last value has a mean absolute error of
2.86 against 2.33 for the same weekday last week;
[Compare two models](compare-two-models.md#on-your-own-data) says how to tell
whether such a gap is real.

[Tasks and forecasts](../api/tasks-and-forecasts.md#your-own-data) gives every
setting of `cases_from_series`: origins as dates or shares of the rows,
`horizon="rest"`, and notes of your own in each case's manifest.

## Missing values and gaps

TimeGym refuses a history or future with missing values, and the built-in
models need one row for every step. Fill the gaps using only values from
before them, never interpolation or a backward fill, and forecast only steps
that were measured. For a model of your own that reads a history with gaps,
`cases_from_series(..., missing="keep")` keeps the history's empty cells
instead; the steps to forecast must still be measured.
[Missing values and gaps](../api/tasks-and-forecasts.md#missing-values-and-gaps)
shows the code.

## Inputs known in advance, and measured ones

A promotion plan, a holiday calendar or a weather forecast is known for each
future step; a state you measure each day, such as whether a store was open,
only up to the origin. Pass them as a table, `cases_from_series(series,
origins, horizon, inputs=table, known_ahead=["promo"])`: they are never
forecast or scored, and a model asks for them with a parameter named
`inputs`. The table must hold only what was known at each origin:
[Inputs](../api/tasks-and-forecasts.md#inputs).

Something that is one value for each forecast, such as a store's size or the
season, can go in each case's context:
[What a model is told besides the history](../api/tasks-and-forecasts.md#what-a-model-is-told-besides-the-history).

## Forecasts made elsewhere

Forecasts from a model TimeGym cannot run, made earlier or by another program,
get the same checks and metrics. Pass one per case, in order:

```python
from timegym import ForecastRun

made_elsewhere = [np.full(14, case.task.history.iloc[-1, 0]) for case in cases]
run = ForecastRun.from_forecasts(cases, made_elsewhere, name="last value, saved")
run.report.assert_passed()
```

## Readings taken at irregular times

Readings that arrive at irregular times, such as a sensor that reports when it
can, need to be put on a regular grid first, without letting a later reading
fill an earlier step:
[Irregular readings](../api/data-preparation.md#irregular-readings).

## What a backtest cannot tell you

Scored against what happened, one forecast's error mixes the model's mistakes
with the noise of that future, so a lucky model can look good on a few
origins. Use many origins, compare models on the same cases, and use the
scorecard on TimeGym's own series to see which kinds of series your model gets
wrong ([What TimeGym tests, and what it does not](../concepts/scope.md#on-your-own-data)).
Every model you try on the same cases raises the chance that one wins by luck:
`timegym.track_tries(path)` keeps count across sessions, and
`timegym.hold_out(after=...)` keeps the last dates for one final test
([Count every model you try](compare-two-models.md#count-every-model-you-try)).
The [Real-data forecasts tutorial](../../tutorials/07_real_data_forecasts.ipynb)
and the [examples](../examples.md) show backtests on real data.
