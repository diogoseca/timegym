# Using TimeGym from an agent or a script

This page is for a coding agent, or a person writing a script, that adds
TimeGym to a project: the calls to make, the text they return, and the
mistakes that make every forecast fail. Each item links to the page that
explains it.

## Install

```bash
pip install timegym
python -c "import timegym; print(timegym.__version__)"
```

TimeGym needs Python 3.11 or later. It installs pandas, NumPy, SciPy,
scikit-learn and Matplotlib, and needs no GPU or network access.

## The calls

```python
from timegym import LastValueForecaster, Pipeline

model = LastValueForecaster()             # the model to test: anything with fit and predict
pipeline = Pipeline(model)
pipeline.run(["trend"], instances=2).assert_passed()   # check the wiring on 4 series first

result = pipeline.run()                   # 200 series; the time grows with the model's fit time
print(result.scorecard)                   # the scorecard as Markdown text
table = result.scorecard.table            # the same numbers as a pandas DataFrame
result.assert_passed()                    # raises AssertionError on a malformed forecast or a crash
```

- `print(result.scorecard)` gives a Markdown heading with the overall score, a
  table with one row per kind of series and its score at each noise level, the
  rows the model is good at and fails at, the output checks with their counts,
  and a legend ([Reading the scorecard](reading-the-scorecard.md#print-it-as-markdown)).
- `result.scorecard.table` has one row per kind of series and noise level, with
  the columns `pattern`, `title`, `noise`, `noise_sd`, `score`, `score_low`,
  `score_high`, `verdict` (the band), `settled`, `attainable`, `mistakes`,
  `unavoidable_mse`, `avoidable_mse`, `mse`, `instances` and `failed_checks`.
- `result.checks` is a list of dictionaries, one per output check, with its
  `title` and how many forecasts `passed` and `failed` it.
- `result.metrics` is a DataFrame with one row per series and its errors.
- Print these, not the result object itself, whose text holds every case.

A score is never a pass mark: TimeGym sets none for accuracy. Only
`assert_passed()` and a comparison with a saved baseline fail
([Use TimeGym in CI](use-in-ci.md)).

## The model

`fit(history)` receives a pandas DataFrame with one column per series; a
single series is named `"y"`. `predict(future_index)` receives the labels to
forecast and returns one value per label: a list, a NumPy array, a pandas
Series or DataFrame, or a `Forecast`. A returned Series must be indexed by
`future_index` and either unnamed or named like the history's column
([Your own model](your-own-model.md)).

## Mistakes that make every forecast fail

| What you see | Why | Fix |
| --- | --- | --- |
| A `TypeError` when the pipeline is made, or every case failing *Runs without errors* with `missing 2 required positional arguments` | A forecast function was given in place of a model | Wrap it in a class with `fit` and `predict` ([A forecast function](your-own-model.md#a-forecast-function)) |
| A `TypeError` when the pipeline is made: *comes from sktime* or *comes from Darts* | Their models take other arguments than `fit(history)` and `predict(future_index)` | Wrap the model in a class ([Classic forecasting methods](classic-methods.md#sktime-darts-and-other-libraries)); a StatsForecast model goes in as it is |
| Every case fails *Returns every series, in order* | `predict` returned a Series named differently from the history's column, such as statsmodels' `"simulation"` | Rename it, or return `.to_numpy()` |
| Every case fails *Forecasts the requested dates* | `predict` returned a Series indexed from 0 | Index it with `future_index` |
| Every case fails *Runs without errors* with `cannot pickle` | The model holds something that cannot be copied, and TimeGym copies the model before each series | Give it a `clone_unfitted()` method ([Run time and large models](run-time.md#a-large-pretrained-model)) |
| On your own data, every built-in model fails with `Step-based models require a regular history index` | Rows are missing from the series | Fill the gaps with earlier values ([Missing values and gaps](../api/tasks-and-forecasts.md#missing-values-and-gaps)) |
| `result.scorecard` raises `This run has no scorecard` | The run used your own data (`cases=`), which has no answer key | Read `result.metrics` and `result.checks` |
| `plot_forecasts()` raises a `ValueError` | The run dropped its series once they were scored | Run again with `keep_data=True` |
| A `FutureWarning` or `DeprecationWarning` | An old name, which still works | Use the name the warning gives ([Upgrading](upgrading.md)) |

## Pages to read next

- [Reading the scorecard](reading-the-scorecard.md): what each number means.
- [Your own data](your-own-data.md): a backtest on the project's own series.
- [Compare two models](compare-two-models.md): which comparison to use.
- [Words these pages use](../concepts/how-timegym-decides.md#words-these-pages-use):
  the meaning of each word TimeGym uses.
- [API reference](../reference.md): every public name.
