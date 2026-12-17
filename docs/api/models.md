# Models and reductions

Built-in forecasters and the sklearn reduction: `LastValueForecaster`,
`SeasonalLastValueForecaster`, `MeanForecaster`, `SeasonalMeanForecaster`,
`DriftForecaster` and `GaussianAR1Forecaster` from `timegym`; `SklearnForecaster`
and `REDUCTIONS` from `timegym.models`.

Five simple forecasters return point forecasts, one class each, named for the
forecast it makes:

- `LastValueForecaster()` repeats each series' last value at every step (the
  naive forecast). It is the forecaster the home page and the Quick start score.
- `SeasonalLastValueForecaster(period)` repeats the last `period` values, so
  each step gets the last value seen at the same point of the cycle (seasonal
  naive). It needs at least `period` rows.
- `MeanForecaster()` repeats the mean of the whole history (the mean method).
- `SeasonalMeanForecaster(period)` forecasts each step with the mean of all past
  values at the same point of the cycle (for yes/no values, the share that
  happened there). It needs at least `period` rows.
- `DriftForecaster()` extends the straight line from the first to the last
  observation (the drift method) and needs at least two rows.

Only the two seasonal ones take a `period`, a positive integer. The others have
nothing to set, so reports and scorecards show them by name
(*LastValueForecaster: 51/100*). Every one replays from a report. With two or
more rows of history, built-in step models require a regular index and
immediately following consecutive future labels. With one row, these five
can only require increasing future labels after the history.

The four that are the textbook benchmarks, `MeanForecaster`,
`LastValueForecaster`, `SeasonalLastValueForecaster` and `DriftForecaster`,
take `intervals=(80, 95)`: central prediction intervals of those widths, in
percent, returned as quantiles (0.025, 0.1, 0.9 and 0.975 for 80 and 95). They
follow Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*,
section 5.5: a normal distribution around the point forecast. Its standard
deviation starts from `s`, the root of the summed squared one-step errors over
the history divided by their count less the parameters estimated (the book's
equation 5.1). The errors are the values around their mean (one parameter)
for the mean, the one-step changes for the last value, the changes over one
cycle for the seasonal last value, and the one-step changes around their
average (one parameter) for drift. At `h` steps ahead of `T` rows it is
`s * sqrt(1 + 1/T)` for the mean, `s * sqrt(h)` for the last value,
`s * sqrt(k + 1)` for the seasonal last value, with `k` whole cycles before
the step, and `s * sqrt(h * (1 + h / (T - 1)))` for drift. Each formula
assumes the benchmark's own model with uncorrelated normal errors. On another
series, such as a random walk observed with noise, the intervals are too wide
or too narrow, and `result.coverage()` shows which. With intervals the
history needs one row more than the point forecast alone. Without
`intervals` the forecasts, and the names in reports, are as before;
`SeasonalMeanForecaster` and `NaiveForecaster` give no intervals.

`NaiveForecaster(strategy="last", period=1)` is the older spelling of the five,
chosen by `strategy` (`"last"`, `"mean"`, `"seasonal"`, `"seasonal_mean"` or
`"drift"`). It makes the same forecasts as the class for its strategy and still
works, with a warning that names that class; it will be removed in a later
release. Reports that name it still replay.

`GaussianAR1Forecaster(n_samples=256, seed=0, levels=DEFAULT_LEVELS)` requires at
least five observations of history. It fits an intercept and lag coefficient by
OLS per target and pools residual cross-target covariance with `n - 3` degrees
of freedom for `n` rows of history. Its `Forecast` carries the iterated fitted
conditional mean, paired Gaussian trajectories of shape `(n_samples, H, D)`, and
empirical marginal quantiles at the requested levels (by default 0.1, 0.5, 0.9).
At least two samples are required. A nonnegative integer seed repeats the draws;
`seed=None` uses fresh randomness. Parameter-estimation uncertainty is omitted;
this fitted model is not the known-parameter reference.

`timegym.models.SklearnForecaster(steps, window_length=12, reduction="recursive",
horizon=None)` reduces a cloned sklearn pipeline to multi-step forecasts. Each
input flattens `window_length` consecutive rows across all targets, oldest row
first; transforms fit only those training windows. `timegym.models.REDUCTIONS`
is `("recursive", "direct", "multioutput")`. `recursive` fits one one-step
regressor per target and appends each predicted target vector to the window.
`direct` fits one regressor per horizon step and target, each predicting from
the last observed window. `multioutput` fits one regressor per target for the
whole horizon vector, wrapping the final step in `MultiOutputRegressor` when it
lacks native multioutput support. `direct` and `multioutput` need a positive
integer `horizon`, forecast at most that many steps, and need at least
`window_length + horizon` rows of history; `recursive` needs `window_length + 1`.
All three return point outputs only. Given a case's
[inputs](tasks-and-forecasts.md#inputs), each window also holds the known-ahead
values at the step it forecasts (every step of the horizon for `multioutput`);
columns known only up to the origin are left out, and the baselines ignore
inputs. `steps` must end in an sklearn regressor. Before each case a pipeline copies
the model with `clone_unfitted()` for native instances, sklearn's configuration clone for
estimators, and otherwise a deep copy, so a plain class with `fit` and
`predict` can be passed as an instance; the original is never fitted. A
`clone_unfitted()` that returns the original object is rejected. Whether a model is an sklearn regressor
is read from its sklearn tags after checking for `get_params`. scikit-learn is installed
with TimeGym and imported only when an sklearn object is used.

A model from StatsForecast, such as `AutoETS(season_length=12)`, goes into
`Pipeline` as it is. It is recognised by the module its class comes from, so
TimeGym never imports StatsForecast. Each case deep-copies it and wraps the
copy: `fit` keeps the history, and `predict` calls the model's
`forecast(y, h, level=[80, 95])` once for each series, on a copy of its own.
The mean is the point forecast, and the 80% and 95% intervals are the
quantiles at 0.025, 0.1, 0.9 and 0.975. A model whose `forecast` refuses
`level`, such as `CrostonClassic` built without `prediction_intervals`, or
returns no intervals, gives the mean alone. The future labels must continue a
regular history, as for the built-in models. A model from sktime or Darts is
refused when the pipeline is made, with a `TypeError` that says how to wrap it;
[Classic forecasting methods](../guides/classic-methods.md) shows those
wrappers and the book's other methods.

## Signatures

::: timegym.LastValueForecaster

::: timegym.SeasonalLastValueForecaster

::: timegym.MeanForecaster

::: timegym.SeasonalMeanForecaster

::: timegym.DriftForecaster

::: timegym.GaussianAR1Forecaster

::: timegym.models.SklearnForecaster
