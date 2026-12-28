# Scorecards and the scenario grid

One call that tells you what a forecaster can and cannot do:
`Pipeline.run()` and its `result.scorecard`, a `Scorecard` from `timegym`, the grid itself
(`PATTERNS`, `Pattern`, `GridCell`, `scenario_grid`) from `timegym`, and the
lower-level `verdict`, `VERDICTS`, `ScorecardComparison`, `noise_levels`,
`NOISE_LOW` and `NOISE_HIGH` from `timegym.scorecard` and `timegym.grid`.

```python
from timegym import LastValueForecaster, Pipeline

result = Pipeline(LastValueForecaster()).run()
card = result.scorecard
card                       # in a notebook: the image
card.plot()                # the same image, as a Matplotlib figure
print(card)                # Markdown summary and table
card.save("scorecard.png") # or .svg / .pdf
```

## The grid

`PATTERNS` is ten kinds of series, in plain words. Each `Pattern` carries a
`title`, an `aka` (the textbook name), and two sentences: `predictable`, what a
forecaster that knew the process could get right, and `unpredictable`, what no
forecaster can get right by design. `build(noise, history_length, horizon)`
returns the row's `Scenario`, and `attainable_by` holds the right kind of
model for the row, whose score is the attainable score (see
[What a fitted model could score](#what-a-fitted-model-could-score)).

| Key | Title | What can be predicted | What cannot, by design |
| --- | --- | --- | --- |
| `noise` | Pure noise | Only the average, zero: the best forecast is a flat line at zero. | Every individual value. Any pattern a model finds here is invented. |
| `level` | Noise around a fixed level | The level, estimated from the whole history. | Each wiggle around the level. |
| `trend` | Straight-line trend | The line, extended any number of steps ahead. | The noise around the line. |
| `seasonal` | Repeating seasonal cycle | The repeating shape, any number of steps ahead. | The noise around the cycle. |
| `trend_seasonal` | Trend + seasonal cycle | Both the line and the repeating shape. | The noise around them. |
| `level_shift` | Sudden level shift | The new level, from the history since the jump. | The noise. Older history sits at the old level and misleads. |
| `mean_reverting` | Mean reversion (AR(1)): shocks fade | The pull back to the average: a gap halves in about three steps. | New shocks. After about ten steps only the average is left; measurement noise hides where the series is now. |
| `cycles` | Irregular cycles (AR(2)) | The rest of the current swing, fading over the next cycles. | When the next swings come and how big they are; noise hides the current phase. |
| `random_walk` | Random walk: shocks never fade | Where it is now: the best forecast is flat at the current level, smoothed when noisy. | The direction of the next move. Uncertainty grows without limit with the horizon. |
| `random_walk_drift` | Random walk with drift | The current level plus the steady drift. | The wandering around the drift line, which grows with the horizon. |

The last four rows are autoregressive; [Synthetic scenarios](../stress-cases.md#the-core-scenarios) explains how mean reversion, irregular cycles and the random walk differ.

`noise_levels(levels=2)` returns `(name, sd)` pairs from low to high: two
levels by default, `("Low noise", 0.5)` and `("High noise", 2.0)`.
An integer `n >= 2` spaces `n` levels geometrically between `NOISE_LOW = 0.5`
and `NOISE_HIGH = 2.0`, so every grid keeps both extremes; three levels are
named Low, Medium and High. A list of standard deviations is used as given.
The noise is the standard deviation of an error added to each observation. For
the AR and random-walk rows it is measurement noise on top of the hidden
process, so the answer key comes from an exact Kalman filter.

`scenario_grid(patterns=None, noise_levels=2, *, history_length=120,
horizon=24, index=None)` returns one `GridCell(pattern, title, noise, noise_sd, scenario,
definition)` per pattern and noise level, rows first. Each `scenario` is an
ordinary `Scenario` that can also be passed to `pipeline.run`, and `definition` is the `Pattern` the row comes from.
`patterns` takes keys of `PATTERNS` and `MORE_PATTERNS` and Patterns of your own
([Your own kind of series](#your-own-kind-of-series)).

## More rows by name

`MORE_PATTERNS` holds rows for what exponential smoothing and ARIMA models are
built to tell apart, for messier series, and for an input a model should
leave out (Hyndman and Athanasopoulos, *Forecasting: Principles and
Practice*, 3rd ed., sections 7.3, 8.2, 8.3, 9.4, 9.9, 12.1, 13.2 and 13.9). They are not on the
default card, so no score, total or saved baseline moves; ask for them by key,
alone or beside the ten:

```python
from timegym import MORE_PATTERNS, PATTERNS, Pipeline

Pipeline(model).run(MORE_PATTERNS)                       # the eight rows
Pipeline(model).run(["damped_trend", "short_memory"])    # two of them
Pipeline(model).run([*PATTERNS, *MORE_PATTERNS])         # eighteen rows
```

| Key | Title | What can be predicted | What cannot, by design |
| --- | --- | --- | --- |
| `damped_trend` | Damped trend: the trend fades | Where the series is heading now, and that the push fades: the best forecast bends to a flat line. | New pushes. Uncertainty grows with the horizon; noise hides the current slope. |
| `growing_season` | Season that grows with the level | The line and the cycle, whose swing grows with the level. | The noise around them. |
| `drifting_season` | Season that drifts | The cycle's current shape, read mostly from the latest cycles. | How each step of the cycle moves next. Uncertainty grows with every cycle ahead. |
| `short_memory` | Short-memory shocks (MA(1)) | The level, and at the next step a part of the latest shock. | Every step after the next beyond the level; noise hides the latest shock. |
| `two_seasons` | Two seasonal cycles | Both cycles, any number of steps ahead. | The noise around them. |
| `outliers` | Outliers in the history | The level, read past the spikes. | The noise. The spikes pull an average up, and the steps to forecast have none. |
| `mostly_zeros` | Mostly zeros (intermittent counts) | The average per step: how much comes, not when. | Which steps are nonzero and how big they are; the noise is the spread of the sizes. |
| `unrelated_input` | An input that does not help (spurious regression) | Where it is now, as on the random walk row: the input adds nothing. | The direction of the next move. A model that leans on the input adds the input's moves to its forecast. |

On the damped trend, drifting season and short-memory rows the noise is
measurement noise on top of the process; on the mostly-zero counts it is the
spread of the nonzero sizes. The `unrelated_input` row draws the random walk
row's own series, seed for seed, and hands each case an input named
`indicator`: another random walk, known for the steps to forecast too. Its
answer key leaves the input out, so a model that ignores the input scores
exactly as on the random walk row, and the gap for a model that reads it is
what the input cost. The kinds behind the rows are in
[Scenarios and references](scenarios.md).

## The score

Every forecast error splits into two parts. The **unavoidable** part is the
error a forecaster that knows the process exactly still makes, because the
future noise has not happened yet. The **avoidable** part is the distance from
the forecast to that forecaster's answer (the answer key). A cell's score is

    score = 100 * mean unavoidable / (mean unavoidable + mean avoidable)

where each mean is taken over the cell's instances: the formula is applied
once to the two means, not to each instance. 100 matches the answer key; 50
means the avoidable error equals the unavoidable noise. When instances crash
or fail an output check, the score of the others is multiplied by the share
that passed, so a broken forecast cannot score well. The overall score is the
mean of the cell scores.
[How a score is computed](../concepts/how-timegym-decides.md#how-a-score-is-computed)
explains each part with examples.

The score reads the point forecast, or the mean of the sample paths when there
is no point forecast. Prediction intervals, quantiles and sample paths do not
change it; they are scored separately, with the
[uncertainty metrics](diagnostics.md#uncertainty-metrics).

`VERDICTS` names the bands on the rounded score: 90 or more "Nails it", 70 to
89 "Good", 40 to 69 "Struggles", below 40 "Fails"; `verdict(score)` returns the
band. The code calls a band a verdict (the `verdict` column), but it is not one
of the five verdicts of a check and never fails a test.

## How sure a score is

Ten series per cell are a small sample, so every score comes with a confidence
interval. `card.table` has three columns for it:

- `score_low` and `score_high`: the interval around the score. With other
  series of the same kind the score would come out a little different, and the
  interval shows by how much. Its confidence level is `interval_level`, 95% by
  default. The interval always contains the score. With fewer than two series
  there is no interval (NaN).
- `settled`: True when both ends of the interval fall in the band printed for
  the score.

```python
card.table[["title", "noise", "score", "score_low", "score_high", "verdict", "settled"]]
card.unsettled        # the rows whose interval crosses 90, 70 or 40
```

The printed card adds a question mark to a verdict that is not settled
(`56 Struggles?`) and ends with a line such as `12 of 20 verdicts are not
settled at 10 instances. Run pipeline.run(instances=30) to narrow them.` On the
image, the interval is written under each score as `likely 27 to 77` (one
decimal when both ends round to the same whole number); the band beside it
carries no mark, so the interval shows whether it reaches into another band.

A higher confidence level gives a wider, more cautious interval. Pass
`interval_level` for another level, for example
`pipeline.run(interval_level=0.99).scorecard`. The card keeps it as `card.interval_level`, and the printed
card and the image name it. It is a number between 0 and 1, so `95` raises
`ValueError`.

With ten series the interval is wide. Raise `instances` to tighten it.

The interval reaches further below the score than above it. A few series
usually carry most of a model's error, so a card of ten more often flatters a
model than it wrongs it, and the low end allows for that.

The interval only knows the series the card drew. It cannot see a model that
fails on a kind of series that the card did not happen to draw, and it says
nothing about data that the patterns do not resemble
([What TimeGym tests, and what it does not](../concepts/scope.md)).

### How the interval is computed

This part is for readers who want the statistics.

Each series is left out in turn and the rest are scored as the cell is scored.
How far those scores spread, times a Student t quantile with one degree of
freedom fewer than the series, gives how far the interval reaches above the
score (a jackknife). Below the score it reaches 1 + 1/√n times as far, where n
is the number of series: about a third more at ten series, a fifth more at
thirty. Both distances are taken on the log-odds of the score, so both ends
stay between 0 and 100. When the score, or a score with one series left out,
is exactly 0 or 100 (every instance failed, a perfect forecaster, one instance
that passed among failed ones), the same is done on the score itself and cut
to 0 to 100. An instance that crashed or failed an output check scores zero
wherever it is kept. Nothing is drawn at random, so a cell's interval depends
only on its own series and the level, whichever other patterns were scored.

The low end reaches further because squared errors are skewed. A card that
happens to draw none of the few series with a large error scores too high, and
its series also look alike, so an interval that reached equally far both ways
would lie above the long-run score too often. The factor 1 + 1/√n puts the low
end within a few percent of where simulation says it has to be for the
interval to lie above the long-run score no more often than its level allows,
when each series' avoidable error is a squared normal draw (a chi-square
distribution with one degree of freedom), as it is for a forecast that is off
by the same random amount at every step.

The interval was checked on the 20 default cells with five forecasters of
different kinds, against the score from 6,000 series per cell, on cards of 5
to 100 series. Averaged over the cells, it held that score about as often as
its level says, or more often, for four of the five. For the fifth, a Ridge
regression on lagged values, it fell up to two points short. In a single cell
it can be several points off either way. It holds less often than its level
for a model whose error comes mostly from a few very bad series, because a
small card rarely draws one of them.

## What a fitted model could score

The answer key knows the true parameters; a model fitted to the history has to
estimate them, so even one of exactly the right kind falls short of 100 on
average. `card.table` has a column
`attainable` for that: the score that the pattern's own model family, fitted to
each history, reaches on 200 fresh series of the row, with seeds 1,000,000 to
1,000,199, pooled as a cell is pooled:

    attainable = 100 * mean unavoidable / (mean unavoidable + mean avoidable)

over those 200 series. Every numeric parameter is estimated; everything
structural is given: the period, that there is exactly one break, the number
of lags, that there is measurement noise. The value belongs to the row
(pattern, noise level, history length and horizon), not to the series a card
happens to draw, so on ten series a model of the right kind can land a little
above it. The value is itself an estimate from 200 series, good to about a
point: across blocks of 200 series it moves with a standard deviation of 0.1
to 0.7 points on most rows and 1.1 on the random walk with drift at low noise.

| Pattern | Model family fitted to each history | Low noise | High noise |
| --- | --- | --- | --- |
| `noise` | sample mean | 99.1 | 99.1 |
| `level` | sample mean | 99.1 | 99.1 |
| `trend` | least-squares line | 95.3 | 95.3 |
| `seasonal` | constant + sine wave of period 12, least squares | 97.5 | 97.5 |
| `trend_seasonal` | line + sine wave of period 12, least squares | 93.9 | 93.9 |
| `level_shift` | mean after one break, dated by least squares | 96.7 | 96.7 |
| `mean_reverting` | AR(1) + measurement noise, maximum likelihood | 93.0 | 95.8 |
| `cycles` | AR(2) + measurement noise, maximum likelihood | 92.6 | 92.9 |
| `random_walk` | random walk + measurement noise, maximum likelihood | 99.8 | 98.9 |
| `random_walk_drift` | random walk with drift + measurement noise, maximum likelihood | 87.3 | 90.2 |
| `damped_trend` | damped Holt's method, its weights by least squares, damping between 0.8 and 0.98 | 89.9 | 86.0 |
| `growing_season` | line times a sine wave of period 12, least squares | 91.3 | 91.3 |
| `drifting_season` | seasonal ARIMA(0,1,1) of period 12, maximum likelihood | 99.0 | 97.5 |
| `short_memory` | MA(1), exact maximum likelihood | 98.4 | 98.8 |
| `two_seasons` | constant + sine waves of periods 7 and 30, least squares | 95.8 | 95.8 |
| `outliers` | median of the history | 98.3 | 98.3 |
| `mostly_zeros` | mean of the history | 99.2 | 99.2 |

Read it beside the score. 100 minus the attainable score is what the row's own
model family loses to estimating its parameters from the history. The
attainable score minus the model's score is what this model loses beyond that,
and that is the part worth investigating.

```python
table = card.table
table.assign(lost_on_top=table["attainable"] - table["score"])[
    ["title", "noise", "score", "attainable", "lost_on_top"]]
```

Each `Pattern` carries the model as `attainable_by`, copied fresh for each
series. It is an ordinary model with `fit(history)` and `predict(future_index)`,
so it can be scored like any other:

```python
from timegym import PATTERNS, Pipeline

Pipeline(PATTERNS["trend"].attainable_by).run(["trend"]).scorecard
```

The four maximum-likelihood fits run a Kalman filter with the scale and the
mean (or the drift) solved for in closed form. A `Pattern` without
`attainable_by` (`None`) has no attainable score (NaN). `fitted`, its old name,
still works with a warning: `Pattern(fitted=...)` as an argument, and
`Pattern.fitted()` returning a fresh model. On the image each score is written out of it, as `56 out of 99 · fitted true model`
(`56 out of 99` on the compact image), and colored by how close it comes: red
far below it, gray at about half, blue close to it, glowing from 80% of it. A
row without one is written out of 100, the answer key.

The 20 values of the default grid and the 16 of `MORE_PATTERNS` are stored;
`tools/attainable_table.py` recomputes them. Any other noise level, history length or horizon gets NaN, and
the image scores those cells out of 100, unless you ask for it:

```python
card = pipeline.run(noise_levels=3, simulate_attainable=True).scorecard
```

`simulate_attainable=True` simulates each missing value once and keeps it for the
session. Each autoregressive or random-walk cell takes about 3 to 5 seconds,
the others well under a second; nothing is simulated without it. Its old name
on `pipeline.scorecard(...)` and `timegym.scorecard.scorecard(...)`,
`attainable=True`, still works and warns.

## Your own kind of series

The answer key is what makes a scorecard possible, and you can bring your own:
a kind of series you can simulate, such as a rainfall-runoff model, an outbreak
model or a queue. Write a function that draws one series and says what a
forecaster that knows the process would forecast, wrap it in a `Pattern`, and
pass it in `patterns=` beside the keys of `PATTERNS`. Here is a yes/no row:
rain (1) or no rain (0) at each step, with a chance of rain that rises and
falls over a 12-step cycle.

```python
import numpy as np
from timegym import Pattern, Pipeline, SeasonalMeanForecaster


def simulate_rain(rng, history, horizon, noise):
    """Rain (1) or no rain (0) at each step; the chance of rain follows a 12-step cycle."""
    steps = np.arange(history + horizon)
    swing = 0.45 / (1 + noise)  # 0.30 at low noise (sd 0.5), 0.15 at high (sd 2)
    chance = 0.5 + swing * np.sin(2 * np.pi * steps / 12)
    rained = rng.random(len(steps)) < chance
    ahead = chance[history:]  # the chance at each step to forecast
    return dict(values=rained, mean=ahead, variance=ahead * (1 - ahead))


rain = Pattern(
    key="rain",
    title="Rain or no rain",
    aka="a yes/no outcome with a chance of rain that follows a cycle",
    predictable="The chance of rain at each point of the cycle.",
    unpredictable="Whether it actually rains.",
    simulate=simulate_rain,
    attainable_by=SeasonalMeanForecaster(period=12),
)

model = SeasonalMeanForecaster(period=12)
card = Pipeline(model).run(
    ["seasonal", rain],  # a built-in row beside yours
    simulate_attainable=True,  # also score each row's own model, fitted to each history
).scorecard
```

For each series the scorecard calls `simulate(rng, history, horizon, noise)`:
`rng` is a NumPy random generator seeded by the card, `history` and `horizon`
are the lengths the card asks for (120 and 24 by default), and `noise` is the
column's standard deviation. It is called by position, so the names are
yours. The function returns a dict:

- `values`: every step, history and horizon together. For a yes/no outcome,
  True and False or 1 and 0. For several series, one column each.
- `mean` and `variance`: the true mean and variance of each step to forecast,
  given the history. This is the answer key.
- `covariance` (optional): for steps to forecast that move together. Only the
  dependence check reads it; without it the steps count as independent.
- `context` (optional): a dictionary the forecaster is told besides the
  history, such as this series' season length. A model whose `fit` or
  `predict` has a parameter named `context` receives it, and so does
  `attainable_by`; see
  [What a model is told besides the history](tasks-and-forecasts.md#what-a-model-is-told-besides-the-history).
- `inputs` and `known_ahead` (optional): a dictionary of one array per input,
  with a value for every step, such as `{"promo": promo}`, and the inputs known
  for the steps to forecast, such as `["promo"]`. They reach the forecaster
  and `attainable_by` as [inputs](tasks-and-forecasts.md#inputs) do, so a row
  can test whether a model uses a plan it is handed.

The ten built-in rows tell the model nothing and hand it no inputs; the
`unrelated_input` row of `MORE_PATTERNS` hands one that is there to be left
out.

TimeGym cuts the history from the future and builds the case and its answer
key. Before anything runs, the grid draws one series per cell and says what is
missing or has the wrong length. A kind of series that needs more, such as
values that follow the calendar, can give `build(noise, history_length,
horizon)` instead, returning an object with `generate(seed)`, `kind`,
`history_length` and `horizon`, as `Scenario` has, whose cases carry an answer
key. A Pattern takes `simulate` or `build`, not both.

`noise` is there to use or ignore. The rain row turns higher noise into a
weaker cycle: at low noise (sd 0.5) the chance of rain goes from 20% to 80%
over the cycle, at high noise (sd 2) from 35% to 65%.

For a yes/no outcome the answer key's mean is the chance of rain `p` and its
variance `p(1 − p)`, so the score needs no change: the unavoidable error is the
expected Brier score of a forecaster that knows `p`, and the score is the share
of the expected Brier score that no forecaster could avoid. On the rain row,
with the default ten series:

| Forecaster | Low noise | High noise |
| --- | --- | --- |
| Seasonal mean, the row's own model, `SeasonalMeanForecaster(period=12)` | 92 Nails it | 92 Nails it |
| Historical mean, `MeanForecaster()` | 82 Good | 95 Nails it |
| Last cycle repeated, `SeasonalLastValueForecaster(period=12)` | 52 Struggles | 53 Struggles |

The attainable score is 91 in both columns: the seasonal mean, the share of
rainy steps at each point of the cycle, learned from ten cycles of history. The
historical mean ignores the cycle, which costs about ten points at low noise but wins
at high noise: there the chance moves only 15 points either side of 50%, and
twelve shares learned from ten steps each are noisier than one share learned
from 120. Repeating the last cycle is worse than either, because it copies each
step's outcome along with the cycle; the card lists that as a mistake ("Cycle
out of step" at low noise, "Too wiggly" at high).

`attainable_by` takes the row's own model, copied fresh for each series, or a
class or function that returns one. With it and `simulate_attainable=True`, a pattern of
your own gets an attainable score simulated as for the built-in rows; otherwise
it is NaN, since only the default grid's values are stored. The table,
`save_baseline` and `compare` know the row by its key, so keep the key, and the
pattern, the same between two cards you compare. A key of a built-in pattern is
refused, unless you pass that built-in Pattern itself, such as
`PATTERNS["trend"]`.

## Mistakes and checks

Cells that struggle or fail (a shown score below 70) name up to two **mistakes**. Each instance's error
against the answer key splits exactly into a constant offset (*Forecasts too
high*, *Forecasts too low*, or *Misreads the current level* when it is too
high in some instances and too low in others), a straight-line drift (*Trend too steep*, *Trend
too flat*, *Misjudges the trend*, *Invents a trend*) and the remaining shape
(*Misses the cycle*, *Cycle out of step*, *Exaggerates the cycle*, *Too
wiggly*). A forecast that matches the answer key one step later or
earlier is called *Values one step late* or *Values one step early*. Failed output checks are
mistakes too, for example *Wrong dates: shifted 1 step early*.

`card.checks` (and `report.checks` on any `TestReport`) lists the output checks
in plain words with how many cases passed and failed:

| Check | Title |
| --- | --- |
| `runs` | Runs without errors |
| `dates` | Forecasts the requested dates |
| `series` | Returns every series, in order |
| `shape` | Right number of steps and series |
| `finite` | No missing or infinite values |
| `quantiles` | Quantiles in order |
| `dependence` | Joint spread matches the answer key (only with `checks=[dependence()]`) |

`report.assert_passed()` raises with one line per failed check, for example
`Forecasts the requested dates: failed in 4 of 4 cases`, followed by the
underlying diagnostics.

## Seeds and instances

`instances=10` independent series per cell use seeds `seed, seed + 1, ...`.
The same seeds are used in every cell and the hidden path is drawn before the
measurement noise, so the noise columns are a paired comparison. `seed=None`
draws a fresh seed and keeps it on `card.seed` and in the report metadata, so
an interesting run can be repeated. Raise `instances` (20 or 30) when comparing
close models.

## Dates, other numbers and short histories

Unless you say otherwise, every series is labelled 0, 1, 2, ... and has 120
steps of history, ten whole cycles of 12. Your own data has dates, or numbers
that start elsewhere, and often a shorter history. Forecasting code reads those
labels and that length: it counts the steps to forecast, places dates on a time
axis, looks up where a cycle stands. A bug there can stay hidden on the default
series, so try the same rows in other settings:

```python
import pandas as pd

Pipeline(model).run(index="D")               # days from 2001-01-01
Pipeline(model).run(index="MS")              # the first day of each month
Pipeline(model).run(index=1000)              # 1000, 1001, 1002, ...
Pipeline(model).run(index=pd.period_range("2001-01", periods=144, freq="M"))
Pipeline(model).run(history_length=125)      # the history ends inside a cycle
Pipeline(model).run(history_length=10)       # less than one cycle
```

`index` takes a pandas frequency, a whole number, or a pandas Index of your own
with a label for every step of the history and the horizon; its first labels
are used. It works for `Scenario` objects too, and not for `cases=`, which
carry labels of their own. `history_length` goes down to 8.

Only the labels change. The numbers, what happened and the answer key are the
same under any `index`, so two runs that differ only in it can be compared:

```python
import numpy as np

plain = Pipeline(model).run(instances=30)
dated = Pipeline(model).run(instances=30, index="D")
print(dated.scorecard.compare(plain.scorecard))    # the point forecasts

# the ranges, for a model that gives quantiles
moved = ~np.isclose(dated.metrics["pinball"], plain.metrics["pinball"])
print(moved.sum(), "of", len(moved), "series changed")
print(dated.compare(plain, metric="pinball"))      # and whether they got worse
```

"Unchanged" in every cell means that the model gives the same point forecasts
whatever the labels, and this needs no version of the model that you already
trust. Look at the count for the ranges even when they did not get worse: a
model that ignores the labels changes none, as long as it gives the same answer
twice. One that draws random numbers for its ranges needs a fixed seed first, or
they move from run to run whatever the labels. A model that reads the calendar
may rightly change: one that fits a line to days sees months of 28 to 31 days
under `"MS"`. A large change is worth a look in any model, since the numbers are
the same.

Two things to know when you read a card made this way:

- The cycles stay 12 steps long, which is a year under `"MS"` and 12 days under
  `"D"`. A model that picks its season from the dates, such as 7 for days,
  looks for a cycle these series don't have.
- The stored attainable scores hold under any `index`. At another
  `history_length` the column is empty unless you pass
  `simulate_attainable=True`.

## Compare with a saved baseline

This is a regression test for forecast quality: a test that a model has not
got worse. The comparison point is the version of your model that you last
trusted, saved as a baseline file. Checking that a new version gives exactly
the same forecasts is not a useful test, because every change you make on
purpose changes the forecasts too. The answer key makes the comparison mean
something: on the same series, is the new version further from the best
possible forecast?

```python
# once, on the version you trust
Pipeline(model).run(instances=30).scorecard.save_baseline("scorecard-baseline.json")

# in the test suite, on every change
card = Pipeline(model).run(instances=30).scorecard
diff = card.compare("scorecard-baseline.json")   # same seed, so the same series
print(diff)
diff.assert_no_regression()
```

`save_baseline(path)` writes a small JSON file and returns `path`. It holds a
format name and version, the TimeGym version, the card's title, the grid
(pattern keys, noise standard deviations, history length and horizon), the
seed, the number of instances and, for each cell, its score and each series'
avoidable error in instance order, with `null` for a series that crashed or
failed an output check. Floats are written so that they read back exactly,
and keys are sorted, so the same card always writes the same file. For the
default grid at 30 instances that is 600 avoidable errors, about 17 kB, small
enough to commit beside the tests.

`compare(baseline, *, alpha=0.05)` takes such a file or another `Scorecard`
and returns a `ScorecardComparison`; both give the same result. The two cards
must have the same grid, seed and number of instances, so that they drew the
same series (the labels given by `index` are not part of the grid): otherwise
`compare` raises `ValueError` and says what differs. A
file that is not a baseline, or one written in a newer format than this
TimeGym reads, raises `ValueError` too. Series come from the seed and from
TimeGym's generators, so if a TimeGym release draws other series for the same
seed, save a new baseline from the version you trust.

Each cell gets one of three outcomes in the `change` column:

- `"unchanged"`: every series came out the same as in the baseline. Each has
  the same status (scored, or crashed or failed an output check), and its
  avoidable error agrees with the baseline's up to roundoff: they differ by at
  most `1e-9`, or by `1e-8` times the largest avoidable error in the cell (in
  either version) if that is larger.
- `"changed and worse"`: on the same series, the new version is further from
  the answer key by more than chance would explain, or a series that was
  scored in the baseline now crashes or fails an output check. Only this
  outcome fails `assert_no_regression()`.
- `"changed, no worse"`: the forecasts differ, and the test did not find the
  new version worse.

Five things to keep in mind when you read the result:

- "Changed, no worse" does not mean better. It only means the test did not
  find the new version worse.
- A small worsening can pass. With few series only large ones are found, so
  `compare` warns below 20 instances. Use 30.
- A large worsening can pass too, when only a few series carry it. The test
  asks whether more series got worse, and by more, than coin flips would
  explain, and a series that goes far wrong is one coin flip, however far. The
  score is an average, so it falls all the same: with 1 series in 30 going
  wrong it can drop from 99 to 7. The printed comparison gives the score of
  each such cell that fell by 10 points or more, and how many series are
  further off, and `score_falls` holds their rows. `assert_no_regression()`
  lets them pass with a warning; `assert_no_regression(score_fall=10)` fails
  on them.
- A very small worsening can fail when it shows up on almost every series.
  Adding a ridge penalty of 1 to a least-squares regression on six lags raised
  one cell's mean avoidable error by 0.04% on the default grid at 30
  instances, and the comparison called that cell changed and worse. The table
  and the printed comparison show how far each cell moved, so you can judge
  whether a worse cell matters. When a change is intended, save a new
  baseline.
- The test counts each series as separate evidence. That is right when the
  model handles each series on its own. A model that draws its random numbers
  from one fixed seed adds the same noise to every series, so with another
  seed it is a different model, and the comparison can find it worse.

### How the test works

This part is for readers who want the statistics.

The test is paired: it takes the series scored in both cards and their
differences `d = new avoidable error - baseline avoidable error`. Its
statistic is the mean of `d`. It flips the sign of each difference at random
9,999 times and ranks the observed mean among the flipped means with
[`rank_alarm`](diagnostics.md#statistical-and-metamorphic-diagnostics), a
one-sided p-value for a mean above zero:

```text
p = (1 + number of flipped means >= observed mean) / 10,000
```

The flips are seeded from the card's seed and the number of pairs, so a
cell's p-value repeats exactly and does not depend on which other patterns
were scored. Because several cells are tested at once, Holm's step-down
correction at `alpha` runs across the cells that changed, the cells with at
least one difference beyond roundoff. The sign-flip test conditions on the
sizes of the differences, and whether a cell changed depends only on those
sizes and on how large the errors are, which swapping the two values of a
pair does not change, so restricting the correction to the changed cells
keeps the test valid. A series that was broken in the baseline and is scored
now is left out of the test and counted as newly passing.

The test assumes that, when the new version is no worse, the paired
differences are not shifted upward: symmetric about zero, or below it. It
also assumes that the series' differences are independent.

The same sign flips and Holm's correction compare any two reports in
[`result.compare`](diagnostics.md#compare-two-forecasters-on-the-same-cases),
which asks the two-sided question, better or worse, on your own data too, and
cell by cell on two scorecard runs with
[`by=["pattern", "noise"]`](diagnostics.md#row-by-row-on-the-scorecard).

`ScorecardComparison.table` has one row per cell: `pattern`, `title`,
`noise`, `noise_sd`, `change`, `baseline_score`, `score`,
`baseline_avoidable_mse` and `avoidable_mse` (each card's mean avoidable error over
the series it scored), `p_value` (before Holm's correction; NaN where no
series moved beyond roundoff), `newly_failing` and `newly_passing`, the
numbers of series that crash or fail an output check now but did not in the
baseline, and the reverse, and `series_worse`, the number that moved further
from the answer key. `worse` holds the rows that are changed and worse, and
`score_falls` those that are changed, no worse, whose score fell by 10 points
or more. `assert_no_regression(*, score_fall=None)` raises `AssertionError`
naming each worse cell with its numbers and, with `score_fall`, each other cell
whose score fell by that many points. `baseline_version` is the TimeGym version
that wrote the baseline and `card_version` this card's. `print(diff)` gives a
plain summary, and names the baseline's version when the two differ. This one,
from
[source notebook 13](../../source/13_scorecard.ipynb), compares a lag
regression with an off-by-one bug against the baseline of the correct model,
with 15 of its "changed, no worse" rows left out:

```text
Compared with scorecard-baseline.json (30 series per cell)
  17 cells  changed, no worse
             Pure noise, low noise                             avoidable error 0.0175 -> 0.0177 (+1.1%)
             ...
             Random walk with drift, high noise                avoidable error 5.10 -> 5.02 (-1.6%)
   3 cells  changed and worse
             Repeating seasonal cycle, low noise               avoidable error 0.164 -> 1.21 (+635%), p = 0.0001
             Mean reversion (AR(1)): shocks fade, low noise    avoidable error 0.299 -> 0.358 (+20%), p = 0.0004
             Mean reversion (AR(1)): shocks fade, high noise   avoidable error 0.497 -> 0.546 (+9.9%), p = 0.0002
```

## The Scorecard

`Scorecard` keeps `title`, `table` (one row per pattern and noise level with
`score`, `score_low`, `score_high`, `verdict`, `settled`, `attainable`, `mistakes`,
`unavoidable_mse`, `avoidable_mse`, `mse`, `instances` and `failed_checks`),
`run` (the `ForecastRun` with every series and forecast), `cells`, `seed`,
`instances` and `interval_level`. `good_at` lists patterns scoring at least 70 at every noise level,
`fails_at` those below 40 at some level and `noise_sensitive` those that lose
25 points or more from low to high noise. `unsettled` holds the table rows
whose verdict is not settled.
`report` is the JSON-ready `TestReport`. `plot(*, compact=False)` returns the
Matplotlib figure; `compact=True` draws only the colored scores.
`save_baseline(path)` writes the card's baseline file and `compare(baseline,
*, alpha=0.05)` compares the card with one
([Compare with a saved baseline](#compare-with-a-saved-baseline)).

## Signatures

**Deprecated members below.** `Pattern(fitted=...)` and `Pattern.fitted()`
still work, warn and will be removed in a later release: use `attainable_by`
([Upgrading](../guides/upgrading.md)).

::: timegym.Scorecard

::: timegym.scenario_grid

::: timegym.GridCell

::: timegym.scorecard.verdict

::: timegym.scorecard.ScorecardComparison

::: timegym.Pattern

::: timegym.grid.noise_levels
