# Upgrading

Upgrading TimeGym rarely needs more than a few renamed calls. An old name
keeps working and warns, and the warning says what to use instead. This page
lists every old name since 1.4 with its replacement, then the few changes that
cannot warn, which are the ones to read before you upgrade.

```bash
pip install --upgrade timegym
```

## See every old call in your code

Old names warn with a `FutureWarning`, which Python shows by default. Releases
up to 1.16.1 warned with a `DeprecationWarning`, which Python shows only for a
call written in the script or notebook you run, not in a module it imports.
To see every warning, or to make each one an error in your tests:

```bash
python -W always::FutureWarning -W always::DeprecationWarning your_script.py
pytest -W error::FutureWarning -W error::DeprecationWarning
```

## Changes that do not warn

These changes cannot warn, so code that relies on the old behaviour changes
without a message, or fails with an error that does not name the cause.

| Since | What changed | What to do |
| --- | --- | --- |
| 1.16.1 | `run()` drops each series and forecast once it is scored, so `result.cases[i].case` and `.forecast` are `None` | Pass `keep_data=True` to keep them |
| 1.16.1 | `run()` with scenarios named draws each one 10 times instead of 3, and `run()` with nothing named draws the scorecard's series instead of the five `default_scenarios()` | Pass `instances=3` for the old number, or name the scenarios |
| 1.16.1 | A new case's manifest says `"history_length"` where it said `"context_length"`, so `case.manifest["context_length"]` raises `KeyError` | Read `case.manifest["history_length"]` |
| 1.16.1 | The columns `avoidable` and `baseline_avoidable` of a scorecard comparison's `table` are now `avoidable_mse` and `baseline_avoidable_mse` | Read the new column names |
| 1.16.1 | A scorecard baseline saved by 1.16.1 is format version 2, which 1.14.1 refuses | Read new baselines with 1.16.1 or later; older baselines still load |
| 1.16.1 | Warnings say an old name "will be removed in a later release", where older ones said "in TimeGym 2.0" | Update a warnings filter that matched the old words |
| after 1.16.1 | `task.context` is the dictionary of what a model is told besides the history, no longer the history, and reading it does not warn | Read `task.history` |

## Old names and what replaces them

### Since 1.16.1

| Old | Use instead |
| --- | --- |
| `pipeline.test(...)` | `pipeline.run(...)` |
| `pipeline.scorecard(...)`, `timegym.scorecard.scorecard(pipeline, ...)` | `pipeline.run(...).scorecard` |
| `context_length=` (in `Scenario`, `run`, `scenario_grid`, `default_scenarios` and others) | `history_length=` |
| `scenario.context_length` | `scenario.history_length` |
| `ForecastTask(context=history)`, `task.context` as the history | `ForecastTask(history, ...)`, `task.history` |
| `context=` for the history in `pipeline.predict`, `mase`, `rmsse` and `check_shift_equivariance`, and in `fit` of the built-in models and `fit_transform` of the built-in target transforms | `history=`, or pass it by position |
| `context_` on the five simple built-in forecasters | `history_` |
| A metric or check of your own whose argument is named `context` | Name the argument `history` |
| A `build` of your own whose scenario has `context_length` | Give it `history_length` |
| `NaiveForecaster(strategy="last")`, `"mean"`, `"seasonal"`, `"seasonal_mean"`, `"drift"` | `LastValueForecaster()`, `MeanForecaster()`, `SeasonalLastValueForecaster(period)`, `SeasonalMeanForecaster(period)`, `DriftForecaster()` |
| `Pipeline().add(step)...` | A list of steps: `Pipeline([StandardScaler(), Ridge()], window_length=12)` |
| `Pipeline(model_factory=make_model)` | `Pipeline(make_model)` |
| `Pipeline()` with no model | `Pipeline(LastValueForecaster())`, which makes the same forecasts |
| `ForecastRun.from_forecasts(..., metadata={"model": ...})` | `name=` |
| `scores=` | `metrics=` |
| `"mean_reference_mse"` as a metric name | `"avoidable_mse"` |
| `check_dependence=`, `n_calibration=`, `alpha=`, `dependence_seed_offset=` | `checks=[dependence(n_calibration=99, alpha=0.05)]` |
| `entry.result` on an entry of `result.cases` | The entry's parts: `entry.metrics`, `entry.diagnostics`, `entry.manifest` |
| `report.to_json(path)`, `TestReport.read(path)` | `report.save(path)`, `TestReport.load(path)` |
| `scorecard(attainable=True)` | `run(simulate_attainable=True)` |
| `calibration(level=...)`, `Calibration.level` | `interval_level=`, `Calibration.interval_level` |

### Since 1.13.1

| Old | Use instead |
| --- | --- |
| `Pattern(fitted=...)`, `Pattern.fitted()` | `Pattern(attainable_by=...)`, `Pattern.attainable_by` |

### Since 1.4.1

| Old | Use instead |
| --- | --- |
| `Pipeline.plot_tests(...)` | `pipeline.run(..., keep_data=True).plot_forecasts()` |
| `Pipeline.plot_errors(...)` | `pipeline.run(..., instances=20).plot_errors()` |
| `timegym.processes.generate_process`, `timegym.joint_processes.generate_joint_process` | `Scenario(kind, history_length, horizon, parameters, n_targets, seed).generate()` |
| `timegym.processes.process_label` | `timegym.scenarios.scenario_label` |
| `timegym.metrics.empirical_crps` | `crps` |
| `timegym.pipeline.replay_case(report, i)` | `report.replay_case(i)` |
| `from timegym.data.synthetic import default_scenarios` | `from timegym.scenarios import default_scenarios` |
| `timegym.smoothing`: `simple_moving_average`, `exponential_moving_average` | No replacement; source notebook 03 keeps the recipes |
| `timegym.features`: `add_lagged_target`, `cyclical_encoding`, `add_time_features`, `add_tsfel_features` | No replacement; source notebook 04 keeps the recipes |
| `timegym.target`: `multioutput_target`, `onestep_target`, `step_ahead_target`, `fractional_weights`, `fractional_differencing`, and `differencing` with orders that are not whole numbers | No replacement; source notebook 05 keeps the recipes, and `differencing` with whole orders stays |
| `timegym.data.real.get_stock` | No replacement; source notebook 02 keeps it |
| The `plots` and `sklearn` extras, as in `pip install "timegym[plots]"` | `pip install timegym`; they install nothing more (pip warns that the extra is unknown) |

The [changelog](../../CHANGELOG.md) gives each change in full.

## Version numbers

A version is `major.features.fixes`. The second number counts the releases
that added something, the third those that fixed something, and neither
resets the other: after 1.2.7 a new feature gives 1.3.7, and a fix after that
1.3.8. So a jump such as 1.4.1 to 1.12.1 means eight feature releases, not a
break. Only a new major version, 2.0, restarts both counters.

## What stays compatible

- An old name keeps working and warns, naming what to use instead, until a
  release removes it. A removal is listed in that release's changelog entry.
- Reports and scorecard baselines saved by an older version load, compare and
  replay in newer ones.
- A change that cannot warn, such as a renamed table column, is listed in the
  changelog entry and in [Changes that do not warn](#changes-that-do-not-warn).
