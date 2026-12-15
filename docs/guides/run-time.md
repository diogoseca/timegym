# Run time and large models

A run takes about as long as your model takes to fit and forecast, once for
each series. With the built-in forecasters a scorecard takes about a second;
with a large pretrained model it can take most of an hour. This page gives
measured times, says how many times your model is called and copied, and how
to test a large model without loading it again for every series.

## How many times your model is called

TimeGym calls your model once per series: one `fit` and one `predict`, on a
fresh copy of the model. The output checks make no extra calls.

| Run | Series | Calls to `fit` and to `predict` |
| --- | --- | --- |
| `pipeline.run()` | 10 kinds of series × 2 noise levels × 10 series = 200 | 200 each |
| `pipeline.run(instances=30)`, as a comparison with a saved baseline needs | 600 | 600 each |
| `pipeline.run(["trend"], instances=2)`, to check the wiring | 2 × 2 = 4 | 4 each |

The series are forecast one after another, in one process. TimeGym has no
call that sends many series to a model at once.

## Measured times

On a shared 4-core machine:

| Model | Series | Time |
| --- | --- | --- |
| `LastValueForecaster()` | 200 | 1.1 s |
| `LastValueForecaster()` | 600 | 2.9 s |
| `Pipeline(Ridge(), window_length=12)` | 200 | 1.7 s |
| `Pipeline([StandardScaler(), Ridge()], window_length=24)` | 200 | 2.7 s |
| Exponential smoothing (ETS) from statsmodels, in a wrapper | 200 | 2.9 s |
| Gradient boosting on lagged values, in a wrapper | 200 | 8.4 s with one thread; 96 s with the library's default threads |

The last row is worth a second look. A library that starts several threads
for every small fit can spend more time starting them than fitting, above all
on a busy machine. Setting `OMP_NUM_THREADS=1` before Python starts made that
run more than ten times faster.

The models scored for the TimeGym manuscript took these times, on one thread,
for 30 series per cell (600 series):

| Model | Time for 600 series |
| --- | --- |
| Last value | 4.1 s |
| Seasonal last value | 5.3 s |
| Theta method | 9.9 s |
| Exponential smoothing (ETS) | 40 s |
| Gradient boosting on lagged values | 46 s |
| A small neural network on lagged values | 128 s |
| AutoARIMA | 981 s (16 minutes) |
| Chronos (small), a pretrained model, with 100 sample paths | 2,481 s (41 minutes) |

Before a long run, check the wiring on four series:

```python
from timegym import LastValueForecaster, Pipeline

pipeline = Pipeline(LastValueForecaster())   # your model here
pipeline.run(["trend"], instances=2).assert_passed()
```

## The copy before each series

Before each series, TimeGym makes a fresh, unfitted copy of the model you
gave it, so nothing learned on one series leaks into the next. It copies:

1. with the model's own `clone_unfitted()` method, if it has one;
2. with scikit-learn's `clone` for a scikit-learn estimator;
3. otherwise with Python's `copy.deepcopy`.

The original object is never fitted.

For most models the copy costs nothing worth measuring. For a wrapper around a
large pretrained model it copies the whole model for every series, and a
model that holds something that cannot be copied, such as a lock, a GPU
handle or a connection to a server, fails every series with *Runs without
errors* and a message such as `TypeError: cannot pickle '_thread.lock'
object`.

## A large pretrained model

Load the model once, outside TimeGym, and give the wrapper a
`clone_unfitted()` that returns a new wrapper around the same loaded model.
Each series then gets its own wrapper, and the model itself is never copied:

```python
import threading


class LoadedModel:
    """Stands in for a pretrained model loaded once, for example on a GPU."""

    def __init__(self):
        self.lock = threading.Lock()   # like a GPU handle, this cannot be copied

    def forecast(self, values, steps):
        return [values[-1]] * steps


class SharedModel:
    def __init__(self, model):
        self.model = model                     # loaded once, shared by every copy

    def clone_unfitted(self):
        return SharedModel(self.model)         # a new wrapper, the same model

    def fit(self, history):
        self.history = history["y"].to_numpy()
        return self

    def predict(self, future_index):
        return self.model.forecast(self.history, len(future_index))


shared = Pipeline(SharedModel(LoadedModel()))
shared.run(["trend"], instances=2).assert_passed()
```

`clone_unfitted()` must return a new object: returning `self` is refused. The
model is still called once per series, so a model that is fast on a batch of
series is slow here. Forecasts you make in batches yourself can be scored with
`ForecastRun.from_forecasts` ([Your own data](your-own-data.md#forecasts-made-elsewhere)),
with every check and metric but without a scorecard. The
[Ready-made model or your own?](../../examples/ready-made-model.ipynb) example
tests a pretrained model on real data and on the scorecard, and saves its
forecasts so that the page runs without the model.
