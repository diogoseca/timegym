# Reading the scorecard

The scorecard shows, for each kind of series, how close your forecaster came
to the best forecast anyone could make. This page says what each mark on it
means, how sure each score is, and what you can do with a scorecard: save it,
print it, take its numbers, and look at the forecasts behind a score.

```python
from timegym import LastValueForecaster, Pipeline

pipeline = Pipeline(LastValueForecaster())
result = pipeline.run()
card = result.scorecard
card   # in a notebook: the picture below
```

[![The scorecard of the last-value forecaster](../images/scorecard.png)](../images/scorecard.png)

The words on this page are listed with their meaning in
[Words these pages use](../concepts/how-timegym-decides.md#words-these-pages-use),
and [How a score is computed](../concepts/how-timegym-decides.md#how-a-score-is-computed)
gives the formula in full.

<a id="rows-and-columns"></a>

## What each mark means

- **Each row is a kind of series**, such as a straight-line trend or a random
  walk. The code calls it a *pattern* (`PATTERNS`, the `pattern` column).
- **The left column** says what a forecaster that knows how the series was
  made could get right (✓), and what nobody can get right (✗).
- **The two middle columns are the noise levels**: low noise (standard
  deviation 0.5) and high noise (2.0). A cell is one row at one noise level.
- **Each panel shows one series of the cell**: gray dots are the data, the
  black line is the answer key, the blue crosses are the forecast, and the
  dashed line marks where the history ends and the forecast starts.
- **The big number is the score**, from 0 to 100. 100 means as close as the
  answer key; 50 means the avoidable error is as large as the noise nobody
  could avoid.
- **"out of 99 · fitted true model" beside it is the attainable score**: what a
  correctly specified model for that row scores, fitted to histories of the
  same kind.
- **The score's color says how close it comes to that**: red far below it, gray
  at about half, blue close to it, with a soft glow from 80% of it.
- **"likely 27 to 77" under the score is its 95% interval**: on other series of
  the same kind the score would most likely land between 27 and 77.
- **The small capitals on the right are the band**: Nails it, Good, Struggles
  or Fails. When the interval reaches past the band's edges (40, 70 or 90), the
  cell's ten series do not settle the band.
- **The right column names the mistakes** the model made in cells scoring
  below 70.
- **The lines at the top** give the overall score, the rows the model is good
  at and fails at, and whether every forecast passed the output checks.

## The score

Each cell's score compares two errors. The unavoidable error is the noise in
the future that no forecast could avoid. The avoidable error is how far your
forecast is from the answer key: the expected value of each future step, which
TimeGym knows because it made the series.

```text
score = 100 × unavoidable error / (unavoidable error + avoidable error)
```

- **100** is the top: the forecast matched the answer key exactly, as a
  forecaster that knows how the series was made would. No forecast can do
  better.
- **50** means the avoidable error is as large as the noise nobody could avoid.
- **Near 0** means the avoidable error dwarfs the noise: the forecast is far
  from the answer key.

A cell's score uses its ten series together: each of the two errors is
averaged over the ten series, then the formula is applied once. It is not the
average of ten separate scores, so one series that is far off can pull the
cell down a lot. A series whose forecast crashed or failed an output check
counts as zero. The score at the top of the card is the average of the cell
scores.

The rounded score falls into one of four bands:

| Score | Band |
| --- | --- |
| 90 and up | Nails it |
| 70 to 89 | Good |
| 40 to 69 | Struggles |
| Below 40 | Fails |

A band is a label for reading the picture: it never fails a test. In the code
and on the printed card the band is also called the *verdict* (the `verdict`
column, `VERDICTS`), which is not the same as the five results of a check
(`PASS`, `FAIL` and the others) described in
[How TimeGym decides](../concepts/how-timegym-decides.md#from-case-to-verdict).

**Good at** lists the rows whose shown score is 70 or more at every noise
level. **Fails at** lists the rows whose shown score is below 40 at some noise
level.

The score reads only the point forecast. Prediction intervals, quantiles and
sample paths are scored separately, with their own metrics
([tutorial 08](../../tutorials/08_univariate_uncertainty.ipynb)). To check
whether a model's bands hold what they promise on each row, keep the run's
data and call `result.coverage()`:

```python
from timegym import GaussianAR1Forecaster, Pipeline

result = Pipeline(GaussianAR1Forecaster()).run(keep_data=True)
print(result.coverage(by="pattern", cluster="seed"))
```

```text
Coverage of 4,800 values from 200 cases in 10 clusters by seed, with 95% intervals
  A band from the 0.1 to the 0.9 quantile should have 10% of the values below it, 80% inside and 10% above.
                                               below           inside          above           verdict
  pattern noise, 80% (0.1 to 0.9)              8% (4 to 11)    82% (77 to 86)  11% (7 to 15)   about right
                                  …
  pattern trend, 80% (0.1 to 0.9)              0% (0 to 0)     57% (50 to 64)  43% (36 to 50)  too low
  pattern seasonal, 80% (0.1 to 0.9)           10% (6 to 14)   70% (66 to 74)  20% (17 to 22)  too narrow
                                  …
  pattern random_walk, 80% (0.1 to 0.9)        18% (5 to 33)   67% (50 to 83)  16% (3 to 32)   about right
                                  …
```

This model assumes mean reversion. On a trend its band sits too low: 43% of
what happened lands above it and none below. On a seasonal cycle the band is
too narrow, missing on both sides. On the random walk only 67% lands inside,
but the interval, 50% to 83%, still includes 80%: ten seeds of a series that
wanders this far cannot settle it, so the verdict stays about right.
`cluster="seed"` counts each seed once, as the scorecard draws every row on
the same seeds.

### What the last-value forecaster scored

The last-value forecaster scores 51. It nails the random walk at low noise
(99): when every step adds a shock that never fades, the last value is the
best forecast anyone can make. It fails trends and seasons (10 and 3 at low
noise), because repeating the last value cannot follow a line or a cycle.

## How sure each score is

"likely 27 to 77" under a score is its 95% interval: with other series of the
same kind the score would come out a little different, and the interval shows
by how much. Pure noise at low noise reads 56, likely 27 to 77, in the band
Struggles: ten series place it anywhere from Fails to Good. With 30 series per
cell the same row reads 58, likely 45 to 68. The interval reaches further below
the score than above it on purpose: a cell whose few series happen to miss the
hardest cases scores too high and still looks consistent. When the interval
reaches into another band, ten series were not enough to settle the band. The
printed card marks those cells with a question mark, as in `56 Struggles?`, and
`card.unsettled` lists them.

Draw more series per cell for a narrower interval, or ask for a more cautious one:

```python
pipeline.run(instances=30).scorecard          # 30 series per cell, not 10
pipeline.run(interval_level=0.99).scorecard   # a 99% interval: a wider one
```

[Scorecards and the scenario grid](../api/scorecard.md#how-sure-a-score-is)
says how the interval is computed.

<a id="the-triangle"></a><a id="the-attainable-mark"></a>

## The attainable score

"out of 99" beside a score is the attainable score: what the fitted true model
scores, a correctly specified model for that row fitted to histories of the
same kind, such as a straight line for the trend and a repeating cycle for the
seasons. The true settings themselves would give the answer key, which scores
100; the fitted model has to estimate them. Even that model loses a few points to estimating its settings from a
short history, so the attainable score sits a little below 100. The distance
from your score up to it is what your model loses on top of that, and the
score's color shows it at a glance: 78 out of 93 is blue and glows, 10 out of
95 is red. It is another
model's score, not a ceiling your model reaches with more series: the last
value stays near 50 on pure noise however many series it gets. It is estimated
once from 200 series per cell, so it moves by about a point at most and shows
no interval. A row with no such model, such as one of your own patterns,
is scored out of 100, the answer key. The table holds it in the
`attainable` column, and
[What a fitted model could score](../api/scorecard.md#what-a-fitted-model-could-score)
lists the model behind each row.

## The mistakes

Cells scoring below 70 name up to two mistakes. Each one describes how the
forecast differs from the answer key:

| Part of the error | Mistakes |
| --- | --- |
| A constant offset | *Forecasts too high*, *Forecasts too low*, or *Misreads the current level* when it is too high on some series and too low on others |
| A straight-line drift | *Trend too steep*, *Trend too flat*, *Misjudges the trend*, *Invents a trend* |
| The remaining shape | *Misses the cycle*, *Cycle out of step*, *Exaggerates the cycle*, *Too wiggly* |
| A shift in time | *Values one step late*, *Values one step early*: the forecast matches the answer key one step later or earlier |

A failed output check is a mistake too, for example *Wrong dates: shifted 1
step early*.

<a id="scenarios"></a>

## The kinds of series

The scorecard's rows are ten kinds of series, from pure noise to random walks
with drift, each drawn at low noise (standard deviation 0.5) and high noise
(2.0). Each series has 120 steps of history and is forecast 24 steps ahead.
[Scorecards and the scenario grid](../api/scorecard.md#the-grid) lists all ten
with what can and cannot be predicted in each. The
[scenario guide](../stress-cases.md) explains each kind in plain terms, and the
composed and financial ones beyond the scorecard: price jumps, volatility
clusters (GARCH) and hidden regime switches.

Eight more rows are asked for by name, `run(MORE_PATTERNS)` or a few of their
keys ([More rows by name](../api/scorecard.md#more-rows-by-name)):

- **Damped trend**: the push fades; a straight line runs on too far, the last
  value stops too soon.
- **Season that grows with the level**: a cycle of fixed size is too small at
  the end.
- **Season that drifts**: the latest cycles say more than the old ones.
- **Short-memory shocks (MA(1))**: after the next step the best forecast is the
  level.
- **Two seasonal cycles**: a model with one season length gets one cycle at
  best.
- **Outliers in the history**: the spikes pull an average up; the future has
  none.
- **Mostly zeros**: the best forecast is the average per step, a value the
  series never takes.
- **An input that does not help**: the random walk row's series, with another
  random walk handed to the model as an input; a model that leans on it
  scores below the same model on the random walk row.

Every row uses the same seeds, so pure noise and noise around a fixed level
are the same noise, 10 apart. A forecaster that moves with the level, such as
the last value, scores exactly the same on both rows.

<a id="what-run-gives-you"></a>

## What `run()` gives you

`pipeline.run()` is the one call. Its result holds:

| You read | You get | Use it to |
| --- | --- | --- |
| `result.scorecard` | A `Scorecard`: the picture and its table | See what the model is good and bad at |
| `result.report` | A `TestReport`: every case's metrics and output checks | Save them as JSON, compare two models |
| `result.assert_passed()` | An error when a forecast is malformed or the model crashed | Fail a CI build |
| `result.plot_errors()` | How the errors spread, row by row | See whether a score comes from a few bad cases |
| `result.plot_forecasts()` | Every series, with the answer key and the forecast | See the forecasts behind a score |
| `result.coverage()` | The share of what happened inside, below and above each band, with a verdict | Check that the prediction intervals hold what they promise |
| `result.errors_by_step()` | The MAE, RMSE, mean error and error against the answer key at each step ahead | See how fast the error grows, and whether the forecasts drift too high or too low |

The series and forecasts are dropped once they are scored. Pass
`keep_data=True` to keep them, as `plot_forecasts()` and `coverage()` need.

With nothing in the brackets, `run()` draws the scorecard's series. To test
series you choose, pass them first: keys such as `["trend"]`, a `Pattern` of
your own, or `Scenario` objects. Your own data goes in `cases=`; it has no
answer key, so that result has no scorecard
([Your own data](your-own-data.md)).

<a id="what-you-can-do-with-a-scorecard"></a>

## Save it as an image

The file extension picks the format:

```python
card.save("scorecard.png")
card.save("scorecard.svg")
card.save("scores.png", compact=True)   # only the colored scores
```

`card.plot()` returns the Matplotlib figure, to restyle it or place it in a
figure of your own.

## Print it as Markdown

`print(card)` gives the scorecard as Markdown, for a pull request or a log:

```python
print(card)
```

```text
## LastValueForecaster: 51/100

TimeGym scorecard: 10 kinds of series x 2 noise levels, 10 instances each, seed 0.

| Pattern | Low noise | High noise | Mistakes |
|---|---|---|---|
| Pure noise | 56 Struggles? | 56 Struggles? | Misreads the current level |
| Straight-line trend | 10 Fails | 43 Struggles? | Low: Forecasts too low; Trend too flat · High: Misreads the current level |
| Random walk: shocks never fade | 99 Nails it | 87 Good? | none found |
…

14 of 20 verdicts are not settled at 10 instances. Run pipeline.run(instances=30) to narrow them.
```

## Take the numbers as a table

`card.table` is a pandas DataFrame with one row per kind of series and noise
level: the score, the two ends of its interval, the band, the attainable score,
the mistakes and the errors behind the score.

```python
card.table.to_csv("scorecard.csv", index=False)
card.table.to_json("scorecard.json", orient="records", indent=1)
```

`result.save` saves the report: every case's metrics and output checks,
enough to replay one case on another machine:

```python
result.save("report.json")
```

## Look closer at one row

Score one row on its own, at both noise levels, and keep its series to plot
them:

```python
trend = pipeline.run(["trend"], instances=3, keep_data=True)
```

Plot every series behind that row, with the answer key and the forecast:

```python
trend.plot_forecasts()
```

[![The three series of the trend row at each noise level, with the answer key and the last-value forecast](../images/readme-trend-forecasts.png)](../images/readme-trend-forecasts.png)

See how the error spreads over 20 series per noise level:

```python
pipeline.run(["trend"], instances=20).plot_errors(metric="mse")
```

[![Histograms of the error against what happened, 20 series at low and at high noise](../images/readme-trend-errors.png)](../images/readme-trend-errors.png)

`mse` is the error against what actually happened. The default,
`avoidable_mse`, is the error against the answer key: the part your model
could have avoided.

## Next

- [Use TimeGym in CI](use-in-ci.md): fail a build on a broken forecast or on a
  model that got worse.
- [Compare two models](compare-two-models.md): which comparison to use.
- [Scorecards and the scenario grid](../api/scorecard.md): every attribute.
- The [Quick start](../../tutorials/01_quick_start.ipynb) shows the rest: how
  many series to use, what `seed=None` does, and `pipeline.run` on series you
  choose.
