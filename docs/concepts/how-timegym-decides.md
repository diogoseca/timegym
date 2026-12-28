# How TimeGym decides

TimeGym asks three questions of every forecast, in order, and records a verdict
for each with the numbers behind it.

## In short

1. **Is the forecast well-formed?** Right dates, right series in the right
   order, one row per step, no NaN or infinity, quantiles that do not cross. If
   not, the case fails with a named reason and is not scored.
2. **How far is it from the answer key?** TimeGym generated the series, so it
   knows the expected value and the spread of every future step. The point
   forecast is scored against that key and against what actually happened.
   Prediction intervals, quantiles and sample paths are scored separately,
   with their own metrics.
3. **Does it do what you declared?** Optional checks of properties a model
   claims, such as moving its forecast up when the data move up, or giving
   its sample paths the spread and the links between series that the answer
   key has.

TimeGym never turns a score into a pass mark. It reports how far off a forecast
is; you decide what is good enough. The scorecard's bands ("Nails it", "Good",
"Struggles", "Fails") are labels for reading the picture. In the code and on
the printed card a band is also called a *verdict* (the `verdict` column), but
it is not one of the [five verdicts](#what-the-five-verdicts-mean) of a check:
a band never fails `assert_passed`; only a failed output check or a crash does.

## How a score is computed

Each cell of the scorecard, one kind of series at one noise level, gets a
score from 0 to 100:

```text
score = 100 × unavoidable error / (unavoidable error + avoidable error)
```

- The **avoidable error** is the mean squared distance from the point forecast
  to the answer key, over the steps forecast (`avoidable_mse` in the table).
- The **unavoidable error** is the error a forecaster that knows how the series
  was made still makes, because the future's noise has not happened yet: the
  variance of each future step given the past, averaged over the steps
  (`unavoidable_mse`).

100 means the forecast matched the answer key; 50 means the avoidable error
equals the unavoidable one. The score at the top of the card is the average of
the cell scores. A cell's score is not a verdict of its own, and no score fails
a test.

**A cell's series are pooled.** A cell has ten series by default. Each of the
two errors is averaged over them, and the formula is applied once to the two
averages. That is not the average of ten separate scores: one series far from
the answer key can pull the cell down a lot. For
`Pipeline([StandardScaler(), Ridge()], window_length=24)` on the random walk
at low noise, the ten series alone score 99, 97, 98, 91, 89, 100, 15, 85, 97
and 34, which average 80.6, while the cell scores 55.5: the two series that
went wrong carry most of the avoidable error. When some series crash or fail
an output check, the score of the others is multiplied by the share that
passed, so a cell where two of ten crashed scores at most 80.

**24 steps from 120.** Each series has 120 steps of history and is forecast 24
steps ahead, and every step counts the same in the avoidable error. A forecast
that is right next step but drifts away later is marked down on every step it
is off. The last-value forecaster on the straight-line trend at low noise
scores 54.6 when it forecasts 1 step ahead, 40.9 at 6 steps and 9.8 at 24,
because the line moves further from the last value with every step.
`pipeline.run(horizon=..., history_length=...)` changes both, and `index=`
puts the series [under dates](../api/scorecard.md#dates-other-numbers-and-short-histories).

**The noise columns.** The two columns add measurement noise with a standard
deviation of 0.5 and of 2.0 to the same hidden series, drawn with the same
seeds, so the columns compare like with like. The score is measured against
the noise: more noise raises the unavoidable error, so the same mistake costs
fewer points. On the straight-line trend the last value's avoidable error
grows from 2.29 at low noise to 5.37 at high noise, yet its score rises from 10
to 43, because the unavoidable error grows more, from 0.25 to 4.00. Compare
scores across models, and across rows within one column; a higher score at
high noise does not mean a better forecast. `noise_levels=3` adds a middle
column.

**The size of each signal.** The noise levels mean the most next to the size
of what a forecaster should find:

| Kind of series | What a forecaster should find | Its size |
| --- | --- | --- |
| Pure noise | A constant level at 0 | Nothing beyond the level |
| Noise around a fixed level | A constant level | 10 |
| Straight-line trend | A line | 0.1 per step: 12 over the history, 2.4 over the 24 steps ahead |
| Repeating seasonal cycle | A repeating wave | 3 above and below the middle, every 12 steps |
| Trend + seasonal cycle | Both | A slope of 0.1 per step and a wave of 3 every 12 steps |
| Sudden level shift | The new level | A jump of 6 at step 90, so the last 30 steps of the history sit at the new level |
| Mean reversion (AR(1)) | The pull back to the average | Each gap keeps 0.8 of itself per step; shocks with standard deviation 1.0 |
| Irregular cycles (AR(2)) | The rest of the current swing | Swings about 16 steps long; shocks with standard deviation 0.5 |
| Random walk | Where the series is now | Shocks with standard deviation 0.5 that never fade |
| Random walk with drift | Where it is now, and the drift | A drift of 0.1 per step; shocks of 0.5 |

**Good at and Fails at.** The lines at the top of the card list the rows whose
shown score is 70 or more at every noise level (Good at), and the rows whose
shown score is below 40 at some noise level (Fails at). The bands use the
shown score too: 90 and up "Nails it", 70 to 89 "Good", 40 to 69 "Struggles",
below 40 "Fails".

**Only the point forecast.** The score reads the point forecast, or the mean
of the sample paths when a forecast has no point forecast. A forecast's
prediction intervals, quantiles and sample paths do not change it: they are
scored separately, with the
[uncertainty metrics](../api/diagnostics.md#uncertainty-metrics), and
[tutorial 08](../../tutorials/08_univariate_uncertainty.ipynb) shows which of
them notice a range that is too narrow.

[Reading the scorecard](../guides/reading-the-scorecard.md) explains every mark
on the picture, and [Scorecards and the scenario grid](../api/scorecard.md#how-sure-a-score-is)
how the interval beside each score is computed.

## Words these pages use

| Word | Plain meaning |
| --- | --- |
| Series | One sequence of values over time. TimeGym generates its own series; yours come from your data |
| Kind of series | What the series follow, such as a trend or a random walk: a row of the scorecard. The code calls it a *pattern* (`PATTERNS`) |
| Scenario | The recipe that generates one kind of series at one setting, such as a trend with noise of 0.5 |
| Case | One series ready to forecast: its history, the dates to forecast, what then happened, and the answer key when there is one |
| Seed | The number that fixes a generated series, so the same seed gives the same case |
| History | The past the model sees: a pandas DataFrame, one row per time step, one column per series |
| Future index | The time labels the model must forecast |
| Horizon | How many steps ahead the model forecasts |
| Target | One of the series being forecast; a single series is named `y` |
| Forecast | The model's answer: point values, and optionally quantiles or sample paths |
| Answer key | The true expected value of each future step given the past, and its spread, known because TimeGym made the series. The code calls it the *reference* |
| Noise level | The standard deviation of the noise added to each value: 0.5 (low) and 2.0 (high) on the scorecard |
| Cell | One kind of series at one noise level: one score on the scorecard |
| Instance | One of the series of a cell; `instances=` sets how many there are (10 by default) |
| Score | A cell's number from 0 to 100: how close the forecasts came to the answer key, measured against the noise ([how](#how-a-score-is-computed)) |
| Avoidable error | The mean squared distance from the forecast to the answer key |
| Unavoidable error | The error that even the answer key makes, because the future's noise cannot be predicted |
| Band | The label a score falls in: Nails it (90 and up), Good (70 to 89), Struggles (40 to 69), Fails (below 40). The code calls it the *verdict* |
| Settled | A band is settled when the score's 95% interval stays inside it; the printed card marks one that is not with a question mark; on the picture the interval under the score shows it |
| Attainable score | What each score on the card is out of (`56 out of 99 · fitted true model`): what a correctly specified model for that row scores when fitted to histories of the same kind (the `attainable` column) |
| Mistakes | Plain names for how a cell's forecasts differ from the answer key, such as *Trend too flat* |
| Baseline | A saved scorecard file of the version of your model you trust, to compare later versions with (`save_baseline`). The `baseline` argument of `compare` is that file, or the run you compare against |
| Context | What a model is told besides the history, one value per case, such as a product's category. In TimeGym 1.16.1 and earlier, `context` meant the history itself |
| Output checks | The checks of question 1. The code calls them the *forecast contract* |
| Diagnostic | One check's result: a verdict, a message and its evidence |
| Verdict | The result of one check: `PASS`, `FAIL`, `INCONCLUSIVE`, `UNSUPPORTED` or `ERROR` |
| Evidence | The numbers a verdict rests on, saved with it |
| Report | Every case's metrics and diagnostics, with the settings and versions that produced them |

## From case to verdict

```mermaid
flowchart LR
    S["Case<br/>past, future dates,<br/>answer key"] --> M["Your model<br/>fitted on the past"]
    M --> F["Forecast"]
    F --> C{"Well-formed?"}
    C -- no --> X["FAIL<br/>not scored"]
    C -- yes --> R["Scores against what happened<br/>and the answer key<br/>INCONCLUSIVE: no pass mark"]
    C -- yes --> D["Optional checks<br/>checks=[dependence()]"]
    R --> T["Report"]
    D --> T
    X --> T
```

Each case starts at a fixed point in time, the forecast origin, and the model is
fitted from scratch for every case, so nothing learned on one case leaks into
the next.

## What the five verdicts mean

| Verdict | Meaning |
| --- | --- |
| `PASS` | The check was run and satisfied. A pass covers that check only. |
| `FAIL` | Something is wrong: a malformed forecast or a broken declared property. |
| `INCONCLUSIVE` | Measured, but no pass mark is set. Every accuracy metric returns it. |
| `UNSUPPORTED` | Not checked, because the forecast lacks what the check needs, for example quantiles for a quantile loss. |
| `ERROR` | The model raised an exception. It is recorded with its traceback, never turned into a large error. |

A report with no `FAIL` and no `ERROR` means every forecast was well-formed and
every fit and prediction ran; with `checks=[dependence()]`, it also means no
set of sample paths had the wrong covariance: the wrong spread, or the wrong
links between steps or series. It does not mean the forecasts
are accurate. A large error can come from noise in a small test, from a model
too simple for the series, or from a bug, and a fixed pass mark cannot tell
which.

Pass marks on numerical results are a known source of flaky tests
([Nejadgholi and Yang 2019](https://doi.org/10.1109/ASE.2019.00078);
[Dutta et al. 2020](https://doi.org/10.1145/3395363.3397366)). Reporting scores
as `INCONCLUSIVE` keeps that choice with you. Where a check does use a
tolerance, the [diagnostics catalogue](../api/diagnostics.md#diagnostics-catalogue)
states it.

## Declared properties

Some properties hold only for some models, so TimeGym tests them only when you
say they apply. This is property-based testing: a property is written next to
the code and checked on generated inputs
([Claessen and Hughes 2000](https://doi.org/10.1145/351240.351266)), and the
scenarios supply those inputs. A property check runs on its own and returns one
`DiagnosticResult`; `pipeline.run` does not add it to the report.

**Shift equivariance** (`timegym.checks.check_shift_equivariance`)

- *Property:* add a constant `c` to the past and the point forecast moves by
  `c`, that is `f(y + c) = f(y) + c`. The defaults are `shift=10.0`,
  `atol=1e-8` and `rtol=1e-7`.
- *When it holds:* for a model that declares it, such as a last-value or
  moving-average forecaster.
- *When it should not:* a model that clips forecasts at zero, uses absolute
  values as features, or shrinks towards a fixed level breaks it on purpose.
- *Verdicts:* `PASS` or `FAIL` with `max_absolute_error` as evidence; `ERROR`
  when either forecast is malformed; `UNSUPPORTED` without point forecasts.

[Tutorial 03](../../tutorials/03_faults_repairs_and_replay.ipynb) runs it on a
model that declares it.

## Testing the tests

A check earns trust by catching a known fault. The fault fixtures in
`timegym.mutations` break otherwise valid forecasts in known ways, such as
shifting the dates or swapping two series, and each repair should clear the
diagnostic its fault triggered. Injecting known faults to see whether a test
notices is an established way to evaluate tests
([Andrews et al. 2005](https://doi.org/10.1145/1062455.1062530);
[Just et al. 2014](https://doi.org/10.1145/2635868.2635929)). TimeGym's faults
are chosen by hand and change forecasts, not code, so they are called fault
fixtures rather than mutants. See [Fault fixtures](../api/fault-fixtures.md).

## Metrics

[Metrics and diagnostics](../api/diagnostics.md) lists every metric and what it
rewards.

## Where these ideas come from

In software testing, the thing that decides whether an output is correct is
called an oracle. A forecaster has no exact correct output, so TimeGym combines
the partial oracles that [Weyuker (1982)](https://doi.org/10.1093/comjnl/25.4.465)
described; the [TimeGym manuscript](https://github.com/diogoseca/timegym/releases/latest/download/timegym.pdf)
gives the history. In that vocabulary, the three questions above are a partial
oracle, simplified data with known results, and known properties. A
pseudo-oracle is a second program, written independently, whose output the
first must match; a statistical metamorphic test checks a property that holds
only on average, over many outputs, with a known chance of a false alarm:

| Oracle type | TimeGym mechanism | Where to find it |
| --- | --- | --- |
| Partial oracle | The output checks: shape, dates, finiteness and quantile order | `forecast_contract` diagnostics; [Tasks and forecasts](../api/tasks-and-forecasts.md) |
| Simplified data with known results | Synthetic scenarios with an answer key | [Scenarios and references](../api/scenarios.md); [Synthetic scenarios](../stress-cases.md) |
| Known properties | Declared properties such as shift equivariance | `check_shift_equivariance`; [Metrics and diagnostics](../api/diagnostics.md) |
| Pseudo-oracle | Independent NumPy lag-Ridge comparator | Study only, in `experiments/model_faults.py`; not part of the package |
| Statistical metamorphic test | Covariance check of sample paths against the answer key (their spread and their links); calibrated loss alarm | `reference_covariance` diagnostic; the loss alarm is study only |

The [diagnostics catalogue](../api/diagnostics.md#diagnostics-catalogue) gives
the oracle type of every diagnostic the package emits, and the
[capability map](capability-map.md) shows which tutorial exercises each pair of
model behavior and oracle type.
