# Classic forecasting methods

Hyndman and Athanasopoulos' *Forecasting: Principles and Practice*
([online](https://otexts.com/fpp3/), with a
[Python edition](https://otexts.com/fpppy/)) teaches the classic methods:
simple benchmarks, exponential smoothing (ETS), ARIMA, the Theta method,
regression on trend and season, forecasting by decomposition, and averages of
several models. This page shows how to test each of them with TimeGym: what
goes into `Pipeline` as it is, what takes a short class, and, at the end, the
book chapter by chapter.

The examples need two libraries that TimeGym does not install:
`pip install statsforecast statsmodels`, and `sktime` for its section.

## The four benchmarks are built in

The book starts with four simple forecasts that every other method should
beat. All four are built in:

| The book's method | In TimeGym |
| --- | --- |
| Mean | `MeanForecaster()` |
| Naïve | `LastValueForecaster()` |
| Seasonal naïve | `SeasonalLastValueForecaster(period=12)` |
| Drift | `DriftForecaster()` |

```python
from timegym import DriftForecaster, Pipeline

Pipeline(DriftForecaster()).run(["trend"], instances=2).assert_passed()
```

Add `intervals=(80, 95)` to any of the four for the book's prediction
intervals (section 5.5, Table 5.2), returned as quantiles:

```python
from timegym import LastValueForecaster

book = Pipeline(LastValueForecaster(intervals=(80, 95)))
run = book.run(["random_walk"], instances=4, keep_data=True)
print(run.coverage(by=["pattern", "noise"]))
```

Each formula assumes the benchmark's own model: noise around a fixed mean for
the mean, a random walk for the last value and drift, and a season that
wanders like a random walk for the seasonal last value. Where that holds, the
80% interval holds about 80% of what happens. TimeGym's rows are another
matter, and the difference is worth knowing. With 30 series per cell, the 80%
interval held:

| Benchmark | Row | Low noise | High noise |
| --- | --- | --- | --- |
| `MeanForecaster(intervals=(80,))` | Pure noise | 81% | 81% |
| `LastValueForecaster(intervals=(80,))` | Random walk | 92% | 99% |
| `DriftForecaster(intervals=(80,))` | Random walk with drift | 92% | 99% |
| `SeasonalLastValueForecaster(12, intervals=(80,))` | Repeating seasonal cycle | 86% | 86% |

The random-walk rows add measurement noise on top of the walk, which makes
the one-step changes look larger than the walk's own steps, and the formula
widens them with every step ahead: too wide, more so at high noise. The
seasonal row repeats a fixed cycle, so its errors do not grow by whole cycles
as the formula assumes.

## StatsForecast models go in as they are

[StatsForecast](https://github.com/Nixtla/statsforecast) is the library of the
book's Python edition. Give its models to `Pipeline` as they are:

```python
from statsforecast.models import AutoETS, AutoTheta

ets = Pipeline(AutoETS(season_length=12))
ets.run(["trend", "seasonal"], instances=2).assert_passed()
```

For every series, TimeGym copies the model and calls its `forecast` with the
history and the number of steps, asking for the 80% and 95% prediction
intervals. The mean is the point forecast, and the two intervals become four
quantiles (0.025, 0.1, 0.9 and 0.975), so a run checks the intervals as well
as the forecast. A model that gives intervals only when it was built for them,
such as `CrostonClassic`, gives its mean alone. TimeGym never imports
StatsForecast; it is used only when you pass one of its models.

`MSTL(season_length=12)` forecasts by decomposition, as the book's section
5.7 does: it splits off the season with STL, forecasts what is left with a
trend model, and adds the season back. Give it several periods, such as
`MSTL(season_length=[7, 365])`, for daily data with a weekly and a yearly
season.

On the full scorecard (`run(instances=30)`, StatsForecast 2.1.1, one thread),
four of its models scored:

| Model | Score | Time | Where it scores lowest (low noise, high noise) |
| --- | --- | --- | --- |
| `AutoETS(season_length=12)` | 83 | 21 s | Irregular cycles (32, 41): exponential smoothing has no form for a cycle that is not a fixed season. Random walk with drift (69, 75): it misjudges the trend |
| `AutoTheta(season_length=12)` | 79 | 8 s | Sudden level shift (26, 70): at low noise it invents a trend. Irregular cycles (37, 42) |
| `MSTL(season_length=12)` | 74 | 6 s | Irregular cycles (34, 40). Trend and seasonal cycle (66, 66). Sudden level shift (54, 74) |
| `AutoARIMA(season_length=12)` | 87 | 10 min | Sudden level shift (66, 87): at low noise it misreads the current level. Trend and seasonal cycle (83, 68): at high noise its forecast is too wiggly |

## Rows for what ETS and ARIMA tell apart

The ten rows of the default card cover the book's simplest cases.
`MORE_PATTERNS` adds rows, asked for by name, for the distinctions
chapters 8 and 9 are built on: a damped trend (section 8.2), a season that
grows with the level (8.3), short-memory shocks, an MA(1) (9.4), and a season
that drifts, a seasonal random walk (9.9)
([More rows by name](../api/scorecard.md#more-rows-by-name)):

```python
from timegym import MORE_PATTERNS

ets.run(MORE_PATTERNS, instances=2).assert_passed()
```

With 30 series per cell (StatsForecast 2.1.1, one thread), the scores at low
and high noise were:

| Model | Damped trend | Season that grows | Season that drifts | Short-memory shocks |
| --- | --- | --- | --- | --- |
| `AutoETS(season_length=12)` | 78, 69 | 69, 60 | 60, 96 | 87, 98 |
| `AutoETS(model="AAN", damped=True)` | 94, 91 | 1, 11 | 6, 31 | 86, 97 |
| `AutoTheta(season_length=12)` | 53, 63 | 67, 66 | 53, 87 | 81, 94 |
| `AutoARIMA(season_length=12)` | 63, 67 | 39, 58 | 98, 91 | 98, 98 |
| `LastValueForecaster()` | 67, 74 | 1, 11 | 6, 25 | 59, 61 |
| Attainable mark | 90, 86 | 91, 91 | 99, 98 | 98, 99 |

On the damped trend, AutoETS, which chooses between damped and undamped
trends, scores 78 and 69, while damped Holt's method alone scores 94 and 91:
above the attainable mark on these 30 series, which is an average over 200.
AutoARIMA finds the drifting season (98 at low noise), where AutoETS scores 60.
No model reaches the mark of 91 on the season that grows with the level.
Holt-Winters' multiplicative method has twelve seasonal factors to estimate
from ten cycles; a version written for this check scored about 67 at both
noise levels, so the row's mark comes from its own family, a line times a sine
wave.

## Rows for messier series

Three more rows of `MORE_PATTERNS` come from chapters 12 and 13: two seasonal
cycles at once, of 7 and 30 steps (section 12.1), outliers in the history
that the steps to forecast do not have (13.9), and counts that are zero at
four steps in five (13.2). With 30 series per cell, the scores at low and high
noise were:

| Model | Two seasonal cycles | Outliers in the history | Mostly zeros |
| --- | --- | --- | --- |
| `MSTL(season_length=[7, 30])` | 70, 71 | 15, 58 | 72, 72 |
| `AutoETS(season_length=7)` | 4, 31 | 36, 87 | 98, 99 |
| `AutoARIMA(season_length=7)` | 9, 38 | 59, 94 | 98, 98 |
| `CrostonClassic()` | 2, 29 | 54, 93 | 99, 98 |
| `LastValueForecaster()` | 3, 27 | 58, 58 | 53, 54 |
| Attainable mark | 96, 96 | 98, 98 | 99, 99 |

MSTL, the book's method for several seasons, comes closest on the two cycles,
70 and 71; a regression on a sine wave for each period, the harmonic
regression of section 12.1 without its ARIMA errors, reaches 96. No model in
the table reads past the spikes at low noise, where a spike is sixteen noise
widths tall, and MSTL's forecast wiggles with them. The book suggests finding
outliers and replacing those that are errors before fitting; the row's mark
comes from the median of the history. On the
counts, Croston's method scores 99 and 98, and so do AutoETS and AutoARIMA:
the score is by squared error, whose best forecast is the average per step,
and every model that settles on that average does well.

## An input that does not help

Section 7.3 warns that two series that wander can look related when they are
not: a regression of one on the other fits the history and forecasts badly.
The `unrelated_input` row of `MORE_PATTERNS` builds that case. Its series are
the random walk row's, seed for seed, and each case hands the model an input
named `indicator`, another random walk known for the steps to forecast too, as
a published index would be. The answer key leaves the input out. A model reads
the input by asking for `inputs` ([Inputs](../api/tasks-and-forecasts.md#inputs)):

```python
import numpy as np
from timegym import Pipeline


class LevelOnInput:
    """Regress the series on the input, both as they are."""

    def fit(self, history, inputs):
        self.slope_, self.intercept_ = np.polyfit(inputs["indicator"], history.iloc[:, 0], 1)
        return self

    def predict(self, future_index, inputs):
        return self.intercept_ + self.slope_ * inputs["indicator"].to_numpy()


print(Pipeline(LevelOnInput()).run(["unrelated_input"], instances=4).scorecard.table[["noise", "score"]])
```

With 30 series per cell, the scores at low and high noise were:

| Model | An input that does not help |
| --- | --- |
| `LastValueForecaster()` | 98, 76 |
| Regression of the series on the input (above) | 38, 56 |
| Regression of the changes on the input's changes | 97, 72 |
| `Pipeline(Ridge(), window_length=12)`, which reads the input | 66, 78 |
| The same Ridge on the random walk row, without the input | 86, 92 |
| Attainable mark | 100, 99 |

A model that leaves the input out, such as the last value or the StatsForecast
models as TimeGym runs them, scores exactly as on the random walk row. The
regression on the input as it is loses the most, 38 at low noise. Regressing
the changes instead, as the book advises for series that wander, finds a small
weight at low noise and scores 97; at high noise the noise in the changes
moves the weight and it scores 72, below the last value. Ridge loses 20 and 14
points to itself on the same series without the input. A test on one stretch
of real data cannot tell such an input from a useful one; the answer key can.

## Check the prediction intervals, not only the forecast

A model's intervals are part of what it claims. `coverage` counts how often
each interval held what happened, row by row:

```python
run = ets.run(["random_walk_drift", "seasonal"], instances=4, keep_data=True)
print(run.coverage(by="pattern"))
```

With 30 series per cell, AutoETS's 80% interval held 71% of the values on the
random walk with drift (too narrow) and 78% on the seasonal cycle. AutoTheta's
80% interval held 96% on both seasonal rows: too wide, a range that promises
less than the model knows. [Metrics and diagnostics](../api/diagnostics.md) describes
`coverage` and the scores for intervals (`interval_score` is the book's
Winkler score, and `pinball` its quantile score).

## MASE scaled by the seasonal naïve forecast

Every run records `mase`, the mean absolute error divided by that of the
one-step naïve forecast over the history. For seasonal data the book divides
by the error of the seasonal naïve forecast instead. Record that as a metric
of its own, under a new name:

```python
from functools import partial

from timegym.metrics import mase

run = ets.run(["seasonal"], instances=2, metrics={"mase_12": partial(mase, seasonality=12)})
print(run.metrics[["pattern", "noise", "mase", "mase_12"]])
```

On the seasonal cycle, AutoETS's `mase` is about 0.55 and its `mase_12` about
0.77: the seasonal naïve forecast is a harder benchmark on that row, so the
same errors look less good against it.

## statsmodels and other models: a short class

A statsmodels model takes the series when it is built, so wrap it in a class
whose `predict` builds and fits it. This is the book's ETS with a damped trend
and a season:

```python
from statsmodels.tsa.exponential_smoothing.ets import ETSModel


class DampedETS:
    def fit(self, history):            # the past: a DataFrame, column "y" for one series
        self.y = history["y"].to_numpy(dtype=float)
        return self

    def predict(self, future_index):   # the dates to forecast
        fitted = ETSModel(self.y, error="add", trend="add", damped_trend=True,
                          seasonal="add", seasonal_periods=12).fit(disp=False)
        return fitted.forecast(len(future_index))   # one value per date


Pipeline(DampedETS()).run(["trend"], instances=2).assert_passed()
```

A damped trend bends the forecast flat as it goes further ahead. That is the
right bet when growth slows, and a costly one on a series whose line does not
bend: on the straight-line trend it scored 41 at low noise and 67 at high
noise (30 series per cell), where AutoETS, which can choose a trend that does
not bend, scored 87 and 89.

The book's regression on a trend and seasonal dummies (section 7.4) is a few
lines of NumPy:

```python
import numpy as np


class TrendSeasonRegression:
    """Least squares on a straight line and one dummy for each step of a 12-step season."""

    def __init__(self, period=12):
        self.period = period

    def inputs(self, steps):
        return np.column_stack([steps, np.eye(self.period)[steps % self.period]])

    def fit(self, history):
        self.steps = np.arange(len(history))
        self.coef, *_ = np.linalg.lstsq(self.inputs(self.steps),
                                        history["y"].to_numpy(dtype=float), rcond=None)
        return self

    def predict(self, future_index):
        future = len(self.steps) + np.arange(len(future_index))
        return self.inputs(future) @ self.coef


Pipeline(TrendSeasonRegression()).run(["trend_seasonal"], instances=2).assert_passed()
```

On the full scorecard it scored 89 on the trend and seasonal cycle, the
series it describes, where the
[attainable score](reading-the-scorecard.md#the-attainable-score) is 94. On the
straight-line trend it scored 88 against an attainable score of 95: the twelve seasonal
levels it estimates cost it a few points on a series that has no season. On the random
walk it scored 40 at low noise: a line fitted to the whole history is the
wrong bet for a series that wanders.

An average of several models' forecasts (section 13.4) is a class too. This
one averages StatsForecast models through their own `forecast`:

```python
class Average:
    def __init__(self, *models):
        self.models = models

    def fit(self, history):
        self.y = history["y"].to_numpy(dtype=float)
        return self

    def predict(self, future_index):
        h = len(future_index)
        return np.mean([model.forecast(y=self.y, h=h)["mean"] for model in self.models], axis=0)


both = Pipeline(Average(AutoETS(season_length=12), AutoTheta(season_length=12)), name="ETS and Theta")
both.run(["level_shift"], instances=2).assert_passed()
```

On the full scorecard the average scored 82, between AutoETS (83) and
AutoTheta (79) rather than above both. An average gains where the models'
errors cancel; on the irregular cycles both miss in the same way, and the
average scored 35 and 41.

## sktime, Darts and other libraries

sktime's `predict` takes the steps ahead (`fh=[1, 2, ...]`), and Darts
models take a Darts `TimeSeries`, so `Pipeline` refuses their models with a
message that points here. Wrap one in a class:

```python
from sktime.forecasting.theta import ThetaForecaster


class SktimeModel:
    def __init__(self, forecaster):
        self.forecaster = forecaster

    def fit(self, history):            # TimeGym fits a fresh copy for every series
        self.forecaster.fit(history["y"].reset_index(drop=True))
        return self

    def predict(self, future_index):
        steps = list(range(1, len(future_index) + 1))
        return self.forecaster.predict(fh=steps).to_numpy()


theta = ThetaForecaster(sp=12, deseasonalize_model="additive")   # TimeGym's series go below zero
Pipeline(SktimeModel(theta)).run(["seasonal"], instances=2).assert_passed()
```

For a Darts model, build the series in `fit` with
`TimeSeries.from_values(history["y"].to_numpy())` and fit the model on it,
and return `model.predict(len(future_index)).values().ravel()` from
`predict`. Any other library is wrapped the same way: `fit` gets the history
as a DataFrame, and `predict` returns one value for each date
([Your own model](your-own-model.md)).

## Models that fit the past and fail the future

A model can fit its history closely and forecast badly. The book guards
against it with a test set, time series cross-validation (section 5.10) and
the AICc. TimeGym adds two things. Every generated series has an answer key,
so a model that fits the noise shows it as a low score on rows where the
right forecast is known. And `timegym.track_tries` counts every model tried
on the same data, so that the best of many is not called better by luck
([Count every model you try](compare-two-models.md#count-every-model-you-try)).

## The book chapter by chapter

| Chapter | In TimeGym |
| --- | --- |
| 1 to 4: getting started, graphics, decomposition, features | Looking at the data comes before testing a model. The transformations of section 3.1 are built in: `LogTransform`, `BoxCoxTransform` and `DifferenceTransform` ([Target transforms](../../tutorials/04_target_transforms.ipynb)) |
| 5: the forecaster's toolbox | The four benchmarks; MAE, RMSE, MASE, RMSSE, the quantile score (`pinball`), the Winkler score (`interval_score`) and CRPS; time series cross-validation with `cases_from_series`, each origin fitted on its own history ([Your own data](your-own-data.md)). MAPE is left out ([Metrics and diagnostics](../api/diagnostics.md)). The error at each step ahead, with intervals: `result.errors_by_step()` ([Metrics and diagnostics](../api/diagnostics.md#how-does-the-error-grow-with-the-steps-ahead)) |
| 6: judgmental forecasts | `ForecastRun.from_forecasts` scores forecasts made elsewhere, as the [rain example](../../examples/rain.ipynb) scores a weather service's |
| 7: regression | Trend and season: the class above. Predictors known in advance, such as a promotion plan: an inputs table with `known_ahead=`, handed to a model whose `fit` and `predict` ask for `inputs` ([Inputs](../api/tasks-and-forecasts.md#inputs)). Spurious regression (7.3): the `unrelated_input` row, [above](#an-input-that-does-not-help) |
| 8: exponential smoothing | `AutoETS` as it is. Rows where simple, Holt's and Holt-Winters' methods are right: noise around a level, random walk, trend, trend and seasonal cycle; by name, a damped trend and a season that grows with the level (`MORE_PATTERNS`, above) |
| 9: ARIMA | `AutoARIMA` as it is. Rows for random walks with and without drift, mean reversion (AR(1)) and irregular cycles (AR(2)); by name, short-memory shocks (MA(1)) and a season that drifts from year to year (`MORE_PATTERNS`, above) |
| 10: dynamic regression | The straight-line trend and the random walk with drift test the book's question of a deterministic against a stochastic trend |
| 11: hierarchical series | A check of your own can demand that totals add up ([Metrics and diagnostics](../api/diagnostics.md#your-own-output-checks)); TimeGym generates no hierarchy |
| 12: advanced methods | `MSTL` for several seasons, and by name a row with two seasonal cycles (`MORE_PATTERNS`, above); a neural network on lagged values with `Pipeline(MLPRegressor(), window_length=12)`; several series at once ([Multivariate forecasting](../../tutorials/06_multivariate_forecasting.ipynb)); Prophet and bagged models through a short class |
| 13: practical issues | Forecasts within limits: `checks=[within(0, None)]` and `LogTransform`. Averages: the class above. Short series: `history_length=`. Intervals for totals: sample paths and the energy score. A history with empty cells is refused, or kept with `cases_from_series(..., missing="keep")` for a model that reads it, such as statsmodels' `SARIMAX`. By name, rows with outliers in the history and with counts that are mostly zero (`MORE_PATTERNS`, above) |
| Python edition: conformal intervals, neural networks, foundation models | `coverage` checks any interval; a neural network goes in as a scikit-learn regressor or a class of your own; a pretrained model is tested in the [ready-made model example](../../examples/ready-made-model.ipynb) |

What TimeGym leaves out on purpose: plots and features that describe a
series, tests on the residuals inside the history, and ways of making
judgmental forecasts. They help build a model; TimeGym tests its forecasts.
