# Compare two models

TimeGym has three ways to compare forecasters. Which one to use depends on
the question:

| Your question | Use | Where |
| --- | --- | --- |
| Where is each model better? | The two scorecards side by side | [below](#side-by-side) |
| Which of those gaps are more than chance? | `result.compare(other, metric=..., by=["pattern", "noise"])` | [below](#cell-by-cell) |
| Is the gap on one kind of series real? | A paired test on that row alone, with more series | [below](#is-a-gap-real) |
| Did my new version get worse than the one I trust? | `card.compare(baseline)` and `assert_no_regression()` | [Use TimeGym in CI](use-in-ci.md) |
| Which model is better on my own data? | `result.compare(baseline, metric=...)`, or `compare_reports` for several | [below](#on-your-own-data) |
| Did one of the many models I tried win by luck? | `timegym.track_tries(path)` before the first run | [below](#count-every-model-you-try) |

Avoid one shortcut: a single comparison over every case of a scorecard run
averages errors of very different sizes, and it can contradict the scorecard
([why](#why-a-pooled-average-can-disagree-with-the-scorecard)).

The examples on this page compare two simple seasonal forecasters. One
repeats the last 12 values; the other forecasts each point of a 12-step cycle
with the average of all past values at that point:

```python
import pandas as pd
from timegym import Pipeline, SeasonalLastValueForecaster, SeasonalMeanForecaster

last_cycle = Pipeline(SeasonalLastValueForecaster(period=12), name="last cycle")
cycle_mean = Pipeline(SeasonalMeanForecaster(period=12), name="cycle mean")
```

<a id="side-by-side"></a>

## Side by side

Both runs use the same seed, so they see the same series. Put the two scores
next to each other, one row per kind of series and noise level:

```python
a = last_cycle.run().scorecard
b = cycle_mean.run().scorecard
side_by_side = pd.DataFrame({
    "Kind of series": a.table["title"],
    "Noise": a.table["noise"],
    "Last cycle": a.table["score"].round().astype(int),
    "Cycle mean": b.table["score"].round().astype(int),
})
side_by_side
```

```text
                     Kind of series      Noise  Last cycle  Cycle mean
                         Pure noise  Low noise          47          89
                         Pure noise High noise          47          89
                                  …
                Straight-line trend  Low noise           6           0
                Straight-line trend High noise          33           7
           Repeating seasonal cycle  Low noise          47          89
           Repeating seasonal cycle High noise          47          89
                                  …
           Irregular cycles (AR(2)) High noise          35          69
     Random walk: shocks never fade  Low noise          86          33
     Random walk: shocks never fade High noise          70          54
                                  …
```

The cycle mean scores 49 overall and the last cycle 45, but each is better in
10 of the 20 cells. Neither is the better forecaster in general: the cycle
mean is better where the series keeps one level, and the last cycle where the
level moves, as on trends and random walks. Read the rows that look like your
data.

<a id="cell-by-cell"></a>

## Cell by cell, with a test

The table shows where each score is higher, not whether the gap is more than
chance. `compare` with `by=["pattern", "noise"]` pairs the two runs series by
series in every cell and tests each cell, corrected for testing 20 of them:

```python
new = last_cycle.run()
old = cycle_mean.run()
print(new.compare(old, metric="avoidable_mse", by=["pattern", "noise"]))
```

```text
avoidable_mse against the baseline (lower is better; alpha 0.05)
  pattern noise, noise Low noise               worse                0.28 against 0.0312 (+799%) over 10 cases, p = 0.031
                                  …
  pattern trend, noise Low noise               better               3.87 against 52.5 (-93%) over 10 cases, p = 0.031
                                  …
  pattern random_walk, noise Low noise         no clear difference  0.565 against 7.11 (-92%) over 10 cases, p = 0.061
  pattern random_walk, noise High noise        no clear difference  3.36 against 6.78 (-50%) over 10 cases, p = 0.19
                                  …
```

The last cycle is worse in 10 cells and better in 8. On the random walk the
test cannot tell the two apart, although the last cycle scores far higher
there (86 against 33 at low noise): with 10 series in a cell, a cell gets a
verdict only when nearly all of them go the same way. Use `run(instances=30)`
for models that are close, or test one row with more series, as below.

<a id="is-a-gap-real"></a>

## Is a gap on one row real?

Each score has an interval (`score_low` and `score_high` in `card.table`), so
first check whether the two intervals overlap. To test the gap, run both
models on that row alone, with more series, and compare them case by case.
Here is the irregular cycles row at high noise (standard deviation 2), with 30
series:

```python
one_row = dict(noise_levels=[2.0], instances=30)
new = last_cycle.run(["cycles"], **one_row)
old = cycle_mean.run(["cycles"], **one_row)
print(new.compare(old, metric="avoidable_mse"))
```

```text
avoidable_mse against the baseline (lower is better; alpha 0.05)
  last cycle  worse                18.5 against 4.02 (+359%) over 30 cases, p = 0.0001
```

`avoidable_mse` is the error against the answer key, the part a model could
have avoided. The comparison pairs the two models series by series, so the
gap here is not the luck of the draw. For the gap in the overall score, run
both at other seeds and with 30 series per cell, as the
[Quick start](../../tutorials/01_quick_start.ipynb) does.

## Why a pooled average can disagree with the scorecard

The same comparison over a whole scorecard run says the opposite of the
scorecard:

```python
print(last_cycle.run().compare(cycle_mean.run(), metric="avoidable_mse", cluster="seed"))
```

```text
avoidable_mse against the baseline (lower is better; alpha 0.05; cases in one seed move together)
  last cycle  better               5.02 against 18.6 (-73%) over 200 cases in 10 clusters, p = 0.0023
```

The scorecard draws every row on the same ten seeds, and cases with the same
seed share their random numbers, so `cluster="seed"` counts each seed once.
Leave it out only when every row of the comparison holds one series per seed,
as with `by=["pattern", "noise"]`.

Both are right about different questions. The comparison averages the error
over all 200 series, and the errors differ a lot in size from row to row: the
cycle mean's avoidable error is about 50 on the trends and the random walk
with drift, and below 1 on pure noise. Those few large errors decide the
average.
The scorecard divides each row's error by that row's unavoidable noise first,
so every row counts the same. Use the scorecard to judge a model across kinds
of series, and the paired comparison on one row at a time.

## A new version against the one you trust

When the question is whether a change made your model worse, save the
scorecard of the version you trust and compare each new version with it on
the same series. That test looks only for cells that got worse.
[Use TimeGym in CI](use-in-ci.md#fail-when-the-model-got-worse) shows it.

<a id="on-your-own-data"></a>

## On your own data

Your own data has no answer key, so there is no scorecard. Cut your series
into cases ([Your own data](your-own-data.md)), run both models on the same
cases, and compare an error against what happened, such as `"mae"`:

```python
import numpy as np
from timegym import LastValueForecaster, cases_from_series

rng = np.random.default_rng(0)
days = pd.date_range("2024-01-01", periods=140, freq="D")
cases = []
for store in range(16):
    weekly = 10 * np.sin(2 * np.pi * np.arange(140) / 7 + store)
    sales = pd.Series(40 + weekly + rng.normal(0, 3, 140), index=days, name="sales")
    cases += cases_from_series(sales, origins=[84, 98, 112, 126], horizon=7, name="sales",
                               manifest={"store": f"store {store}"})

baseline = Pipeline(LastValueForecaster(), name="last value").run(cases=cases)
candidate = Pipeline(SeasonalLastValueForecaster(period=7), name="last week").run(cases=cases)
print(candidate.compare(baseline, metric="mae", cluster="store"))
```

```text
mae against the baseline (lower is better; alpha 0.05; cases in one store move together)
  last week  better               3.48 against 9.11 (-62%) over 64 cases in 16 clusters, p = 0.0001
```

`cluster="store"` says that the four cases cut from one store's series move
together, so they count as one piece of evidence; leaving it out makes chance
differences look real far more often. `by=` gives one row per value of a
manifest key, such as a region. To compare several models with one baseline,
use `compare_reports`, which corrects for how many were tried.
[Compare two forecasters on the same cases](../api/diagnostics.md#compare-two-forecasters-on-the-same-cases)
explains each setting and how the test works.

<a id="count-every-model-you-try"></a>

## Count every model you try

Try enough models on the same cases and one will beat the baseline by luck,
even on a series that nothing can forecast. `compare_reports` allows for every
model passed to it in one call, but ideas usually come one at a time, over
days. A record of tries keeps the count across calls and sessions. Start it
at the top of the notebook, before the first run, and set the last dates
aside for the final test:

```python
import timegym
from timegym import DriftForecaster, MeanForecaster

record = timegym.track_tries("store-tries.jsonl")  # every run from here on is written to this file
timegym.hold_out(after="2024-05-05")                # the last week is kept for the final test

work = [case for case in cases if case.manifest["origin"] < "2024-05-05"]
final = [case for case in cases if case.manifest["origin"] == "2024-05-05"]

baseline = Pipeline(LastValueForecaster(), name="last value").run(cases=work)
for name, model in [("mean so far", MeanForecaster()), ("straight line", DriftForecaster())]:
    Pipeline(model, name=name).run(cases=work)
candidate = Pipeline(SeasonalLastValueForecaster(period=7), name="last week").run(cases=work)
print(candidate.compare(baseline, metric="mae", cluster="store"))
```

```text
mae against the baseline (lower is better; alpha 0.05; cases in one store move together; counts 3 tries on these cases)
  last week  better               3.4 against 9.53 (-64%) over 48 cases in 16 clusters, p = 0.0001
```

The two models run before count as tries, as if all three had been passed to
`compare_reports` in one call. The baseline is not counted, since the
question is whether anything beat it. Here the gap is far too large to be
luck. Running a model again with the same results counts once, and the
record continues in the same file the next day.

The first comparison on held-out dates is the final test, and every model
scored on those dates before it, in the same session, belongs to it:

```python
final_baseline = Pipeline(LastValueForecaster(), name="last value").run(cases=final)
final_candidate = Pipeline(SeasonalLastValueForecaster(period=7), name="last week").run(cases=final)
print(final_candidate.compare(final_baseline, metric="mae", cluster="store"))
```

```text
mae against the baseline (lower is better; alpha 0.05; cases in one store move together; counts 1 try on these cases)
  last week  better               3.71 against 7.88 (-53%) over 16 cases in 16 clusters, p = 0.0001
Held out: these cases forecast dates after 2024-05-05, kept for the final test, and this comparison is that test. From now on, a forecaster with new results on those dates gets a HeldOutReuseWarning.
```

A model run on those dates afterwards gets a warning, because its result is
no longer a clean final test. The run still returns its result, unchanged:

```python
Pipeline(MeanForecaster(), name="mean so far").run(cases=final)
```

```text
HeldOutReuseWarning: "mean so far" was scored on 7 dates after 2024-05-05, which are kept for the final test. The final test already used them on 14 Dec 2026, with "last value" and "last week", so 3 forecasters have now been scored on those dates and this result is not a clean final test. Report it as such, or wait for dates that have not been used.
```

TimeGym decides which cases score held-out dates from the dates they
forecast, not from how you split them, so a case that reaches past the date
by mistake is caught too. `print(record)` sums up the file:

```python
print(record)
record.stop()  # stop writing to the file
```

```text
Tries recorded in store-tries.jsonl
  dates after 2024-05-05 are kept for the final test
  48 cases, origins 2024-03-24 to 2024-04-21: 4 forecasters, "last value", "mean so far", "straight line", "last week"
  16 cases, origin 2024-05-05 (forecasts held-out dates): 3 forecasters, "last value", "last week", "mean so far"
```

[Count every try on the same cases](../api/diagnostics.md#count-every-try-on-the-same-cases)
says what the file keeps and what the record does not count.
