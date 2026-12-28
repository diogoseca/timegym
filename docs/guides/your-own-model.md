<a id="2-pick-the-forecaster"></a>

# Your own model

Anything with a `fit` and a `predict` method can be tested: a built-in
forecaster, a scikit-learn regressor, or a class of your own that wraps any
library. This page shows each, what `predict` may return, and the mistakes
that make every case fail.

## The built-in forecasters

TimeGym has six forecasters built in. Each one is a simple, standard forecast
that a real model should beat where it is weak:

```python
from timegym import (DriftForecaster, GaussianAR1Forecaster, LastValueForecaster,
                     MeanForecaster, Pipeline, SeasonalLastValueForecaster,
                     SeasonalMeanForecaster)

LastValueForecaster()                    # repeat the last value
MeanForecaster()                         # the average of the history
DriftForecaster()                        # the line from the first value to the last
SeasonalLastValueForecaster(period=12)   # repeat the last 12 values
SeasonalMeanForecaster(period=12)        # the average at each point of a 12-step cycle
GaussianAR1Forecaster()                  # mean reversion, with a range
```

The four that are textbook benchmarks (the last value, the mean, the seasonal
last value and drift) also give prediction intervals, with
`intervals=(80, 95)`. Each goes into a `Pipeline`, which runs it on TimeGym's
series:

```python
result = Pipeline(DriftForecaster()).run()
```

[Models and reductions](../api/models.md) describes each one.

## A scikit-learn regressor

A scikit-learn regressor learns to predict each value from the
`window_length` values before it. Pass it on its own, or as a list of steps
that ends in the regressor, with preprocessing in front; each step is fitted on
the history of each case only. A pipeline made with scikit-learn's
`make_pipeline` can be passed as it is.

```python
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ridge = Pipeline(Ridge(), window_length=12)
scaled = Pipeline([StandardScaler(), Ridge()], window_length=24)
```

To reach 24 steps ahead, the regressor feeds each forecast back in as the
newest value. `reduction="direct"` fits one regressor per step ahead instead,
and `reduction="multioutput"` one regressor for all steps;
[Models and reductions](../api/models.md) says what each needs, and the
[Reductions tutorial](../../tutorials/05_reductions.ipynb) shows when it
matters.

## A model from StatsForecast, statsmodels or sktime

A StatsForecast model, such as `AutoETS(season_length=12)`, `AutoARIMA` or
`AutoTheta`, goes into `Pipeline` as it is, with its 80% and 95% prediction
intervals. A model from statsmodels, sktime or Darts takes a short class
around it. [Classic forecasting methods](classic-methods.md) shows each, and
how the methods of Hyndman and Athanasopoulos' textbook are tested.

## A class of your own

A model is any object with two methods. `fit(history)` gets the series so far:
a pandas DataFrame with one column per series. `predict(future_index)` gets the
dates to forecast, the steps right after the history, and returns one value
for each date. This one repeats the last value it saw:

```python
from timegym import Forecast


class RepeatLast:
    def fit(self, history):            # the series so far, one column per series
        self.last = history.iloc[-1]   # the last row seen
        return self

    def predict(self, future_index):   # the dates to forecast
        return Forecast(future_index, [self.last] * len(future_index))


mine = Pipeline(RepeatLast())
```

It makes the same forecasts as `LastValueForecaster`, so it gets the same
scorecard. TimeGym fits a fresh copy of your model for every series, so nothing
learned on one series leaks into the next
([Run time and large models](run-time.md) says how the copy is made).

## What `predict` may return

`predict` may return any of these:

- a list or a NumPy array: one value per date for one series, or one row per
  date and one column per series;
- a pandas Series or DataFrame;
- a `Forecast`, which can also carry quantiles or sample paths
  ([Write and test a custom model](../../tutorials/02_custom_model.ipynb)).

A pandas Series or DataFrame carries labels, and TimeGym checks them. Its
index must be `future_index`, and its name (or its columns) must match the
history's columns, or be left out. TimeGym's own series have one column, named
`"y"`. A Series indexed from 0 fails the check *Forecasts the requested
dates*, and a Series with another name fails *Returns every series, in order*.
Libraries name their forecasts in their own way (statsmodels calls a
forecast `"simulation"`), so set the index and the name before returning it,
or return its values:

```python
import pandas as pd


class RepeatLastSeries:
    def fit(self, history):
        self.history = history
        return self

    def predict(self, future_index):
        forecast = pd.Series(self.history["y"].iloc[-1], index=range(len(future_index)),
                             name="simulation")           # as some libraries return it
        return forecast.set_axis(future_index).rename("y")   # or: forecast.to_numpy()


Pipeline(RepeatLastSeries()).run(["trend"], instances=2).assert_passed()
```

## A forecast function

If your forecasts come from a function rather than a class, such as
`my_forecast(history, horizon)`, wrap it in a class with `fit` and `predict`
and give `Pipeline` an instance. The function itself cannot go into
`Pipeline`:

```python
def my_forecast(series, steps):
    return [series.iloc[-1]] * steps   # your function here


class MyForecast:
    def fit(self, history):            # the past: a DataFrame, column "y" for one series
        self.history = history
        return self

    def predict(self, future_index):   # the steps to forecast; len(future_index) of them
        return my_forecast(self.history["y"], len(future_index))


Pipeline(MyForecast()).run(["trend"], instances=2).assert_passed()
```

## What a model is told besides the history

Something that is one value for a forecast rather than one per step, such as
a product's category, a setting or the season, can be given to a model as its
context: a dictionary beside the history. A model gets it when its `fit` or
`predict` has a parameter named `context`, such as `fit(self, history,
context)` or `predict(self, future_index, context)`; the built-in models
ignore it, and TimeGym's own series give an empty one.
[What a model is told besides the history](../api/tasks-and-forecasts.md#what-a-model-is-told-besides-the-history)
shows how to give it. Values that change from step to step, such as a
promotion plan, come the same way in a parameter named `inputs`: `fit` gets
every column on the history's dates, `predict` the ones known ahead on the
dates to forecast ([Inputs](../api/tasks-and-forecasts.md#inputs)).

## Try it under dates and on a short history

The scorecard's series are labelled 0, 1, 2, ... and have 120 steps of history,
so a model that misreads dates can look right on them.
`Pipeline(model).run(index="D")` puts the same series under daily dates,
`run(index=1000)` counts them from 1000, and `run(history_length=125)` ends the
history inside a 12-step cycle.
[Dates, other numbers and short histories](../api/scorecard.md#dates-other-numbers-and-short-histories)
shows how to compare two such runs.

## Next

- [Reading the scorecard](reading-the-scorecard.md): what your model's
  scorecard says.
- [Your own data](your-own-data.md): test the model on your own series.
- [Extend TimeGym](../concepts/extend.md): every other place that takes your own code.
