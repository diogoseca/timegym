<a id="use-it-in-ci"></a>

# Use TimeGym in CI

Two tests are worth running on every change to a forecaster: one that fails
when a forecast is malformed or the model crashes, and one that fails when the
model got worse. Both run in a normal test suite, such as pytest.

## Fail on a broken forecast

`assert_passed()` raises when any forecast failed an output check or the model
crashed, with one line per failed check and the reason:

```python
from timegym import LastValueForecaster, Pipeline

pipeline = Pipeline(LastValueForecaster())   # your model here
result = pipeline.run()
result.assert_passed()
```

It passes silently. When a check fails, the error starts with a line such as
`Forecasts the requested dates: failed in 4 of 4 cases`, followed by the
details of each failed case.

For a quick check of the wiring, two series of one row are enough:
`pipeline.run(["trend"], instances=2).assert_passed()`.

## Fail when the model got worse

This is a regression test: a test that a model has not got worse. Checking that
a new version gives exactly the same forecasts is not useful, because every
change you make on purpose changes the forecasts too. The answer key makes the
comparison mean something: on the same series, is the new version further from
the best possible forecast?

Save the scorecard of the version you trust once, as a small file to commit
beside your tests. Then compare each later version with it:

```python
# once, on the version you trust
pipeline.run(instances=30).scorecard.save_baseline("scorecard-baseline.json")

# on every later version
diff = pipeline.run(instances=30).scorecard.compare("scorecard-baseline.json")
diff.assert_no_regression()   # fails on a cell that got worse
```

The comparison uses the same seed, so both versions see the same series. Each
cell is *unchanged*, *changed, no worse* or *changed and worse*, and only
*changed and worse* fails. Here the last-value forecaster was replaced by
`DriftForecaster()`, which follows the line from the first value to the last:

```text
Compared with scorecard-baseline.json (30 series per cell)
   6 cells  changed, no worse
             Straight-line trend, low noise                    avoidable error 2.43 -> 0.226 (-91%)
             …
  14 cells  changed and worse
             Pure noise, low noise                             avoidable error 0.180 -> 0.226 (+25%), p = 0.0001
             …
             Random walk: shocks never fade, low noise         avoidable error 0.0604 -> 0.519 (+759%), p = 0.0001
```

`assert_no_regression()` then raises an `AssertionError` that names the 14
worse cells. A bug that ruins only a few series can bring a cell's score far
down without the test calling the cell worse; `assert_no_regression()` warns
about it, and `assert_no_regression(score_fall=10)` fails when a score fell by
10 points or more. When a change is meant to make some cells worse, save a new
baseline.

Use 30 series per cell: with fewer, only large changes are found, and
`compare` warns below 20. A run of the last-value forecaster at 30 series per
cell took 3 seconds; your model's time grows with its own fitting time
([Run time and large models](run-time.md)).

[Compare with a saved baseline](../api/scorecard.md#compare-with-a-saved-baseline)
says what the file holds, what each outcome means exactly and how the test
works.

## As a pytest file

```python
# test_forecaster.py
from timegym import LastValueForecaster, Pipeline


def make_model():
    return LastValueForecaster()   # your model here


def test_forecasts_are_well_formed():
    Pipeline(make_model()).run(["trend"], instances=2).assert_passed()


def test_no_cell_got_worse():
    card = Pipeline(make_model()).run(instances=30).scorecard
    card.compare("scorecard-baseline.json").assert_no_regression()
```

On your own data there is no answer key, so there is no scorecard to save.
[Compare two models](compare-two-models.md#on-your-own-data) shows the
comparison that works there.
