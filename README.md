# TimeGym

**A gym for time series forecasting algorithms.** TimeGym is a Python package that tests time series forecasters on synthetic series with a known answer: a 0 to 100 scorecard of what each one learns, and checks that catch broken forecasts.

[![Documentation](https://img.shields.io/badge/docs-diogoseca.github.io%2Ftimegym-black)](https://diogoseca.github.io/timegym/)
[![Checks](https://github.com/diogoseca/timegym/actions/workflows/checks.yml/badge.svg)](https://github.com/diogoseca/timegym/actions/workflows/checks.yml)
[![PyPI](https://img.shields.io/pypi/v/timegym)](https://pypi.org/project/timegym/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/diogoseca/timegym/blob/main/LICENSE)

**[Documentation](https://diogoseca.github.io/timegym/)** ·
[Quick start](https://diogoseca.github.io/timegym/tutorials/01_quick_start/) ·
[Guides](https://diogoseca.github.io/timegym/#guides) ·
[Examples](https://diogoseca.github.io/timegym/docs/examples/) ·
[Tutorials](https://diogoseca.github.io/timegym/docs/tutorials/) ·
[API](https://diogoseca.github.io/timegym/docs/reference/) ·
[Changelog](https://diogoseca.github.io/timegym/CHANGELOG/)

```python
from timegym import LastValueForecaster, Pipeline

# put your own forecaster here
pipeline = Pipeline(LastValueForecaster())
result = pipeline.run()
result.scorecard   # in a script: print(result.scorecard)
```

[![The scorecard of the last-value forecaster: a score per kind of series and noise level, with example forecasts](https://raw.githubusercontent.com/diogoseca/timegym/main/docs/images/scorecard.png)](https://raw.githubusercontent.com/diogoseca/timegym/main/docs/images/scorecard.png)

TimeGym is for people who write or maintain forecasting models and want to
know, before they trust one with real data, which kinds of series it
forecasts well and which it gets wrong without raising any error. It checks
that your code can learn what it should, not that your model suits your data:
that is what your backtest tells you
([what TimeGym tests, and what it does not](https://diogoseca.github.io/timegym/docs/concepts/scope/)).

[OpenAI Gym](https://arxiv.org/abs/1606.01540) gave reinforcement-learning
agents a standard set of environments to train and be tested in. TimeGym does
the same for forecasters. It generates time series whose future it already
knows the odds of: noise, trends, seasons, sudden shifts, cycles, levels pulled
back to their mean, random walks, each at low and at high noise. It hands your
forecaster the past, asks for the future, and scores the answer against the
truth. One scorecard shows what your algorithm nails, where it struggles and
where it fails.

<a id="why-not-just-backtest"></a>

## Keep your backtest: this answers a different question

A backtest scores a model against what happened on your own data, so it tells
you how the model does there, and TimeGym does not replace it. What happened is
noisy, though: on a few series a lucky model can look good and a sound one bad.
TimeGym made its series, so it holds the answer key, the expected value of every
future step, and scores each forecast against it. The score carries none of the
future noise that makes a backtest's error jump from one test period to the
next. It still depends on which histories were drawn, and the interval beside
each score shows by how much. The answer key exists only for the series TimeGym generates: on your own data a
backtest over many forecast origins is still the tool, and TimeGym runs one with
the same output checks ([Your own data](https://diogoseca.github.io/timegym/docs/guides/your-own-data/)).

**A score can also hide a bug.** Put the right numbers on the wrong dates and
any scorer that compares arrays gives them exactly the same error. TimeGym
checks the dates, the series and the shape first, and fails the forecast with
the reason before it scores anything.

[![A forecast with the right values on the wrong dates: the same error, a different diagnosis](https://raw.githubusercontent.com/diogoseca/timegym/main/docs/images/alignment-demo.png)](https://diogoseca.github.io/timegym/tutorials/03_faults_repairs_and_replay/)

## Install

```bash
pip install timegym
```

<!-- BEGIN PYTHON SUPPORT -->
Python 3.11–3.15 (`>=3.11,<3.16`), following pandas support.
<!-- END PYTHON SUPPORT -->

<a id="the-example-step-by-step"></a><a id="1-wrap-your-forecaster-in-a-pipeline"></a><a id="2-pick-the-forecaster"></a><a id="3-run-it-and-look-at-the-scorecard"></a>

## What you can test

Anything with `fit` and `predict` goes where `LastValueForecaster()` is:

- one of the six built-in forecasters: `LastValueForecaster()`,
  `SeasonalLastValueForecaster(period)`, `MeanForecaster()`,
  `SeasonalMeanForecaster(period)`, `DriftForecaster()` and
  `GaussianAR1Forecaster()`;
- a scikit-learn regressor, which learns from the last `window_length` values:
  `Pipeline(Ridge(), window_length=12)`;
- your own class: `fit(history)` gets the series so far, and
  `predict(future_index)` returns one value for each date to forecast.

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

[Your own model](https://diogoseca.github.io/timegym/docs/guides/your-own-model/)
shows each of these, and what a model may return.

## What TimeGym checks

Every forecast goes through three questions, in this order.

1. **Is the forecast well-formed?** Right dates, every series in order, the
   right number of steps, no missing or infinite values, quantiles in order,
   and no crash. A forecast that fails one of these output checks fails the
   test with the reason and is never scored, so a bug cannot pass as a
   slightly worse error.
2. **How far is it from the answer key?** The score compares the point
   forecast with the answer key. Prediction intervals, quantiles and sample
   paths are scored separately, with their own metrics
   ([tutorial 08](https://diogoseca.github.io/timegym/tutorials/08_univariate_uncertainty/)).
3. **Does it do what you declared?** Optional checks for properties a model
   claims, such as giving several series the right correlation.

[How TimeGym decides](https://diogoseca.github.io/timegym/docs/concepts/how-timegym-decides/)
explains each step, how a score is computed, and the
[words these pages use](https://diogoseca.github.io/timegym/docs/concepts/how-timegym-decides/#words-these-pages-use).

## Guides

<a id="reading-the-scorecard"></a><a id="rows-and-columns"></a><a id="the-score"></a><a id="what-the-last-value-forecaster-scored"></a><a id="how-sure-each-score-is"></a><a id="the-triangle"></a>
<a id="what-run-gives-you"></a><a id="what-you-can-do-with-a-scorecard"></a><a id="save-it-as-an-image"></a><a id="print-it-as-markdown"></a><a id="take-the-numbers-as-a-table"></a><a id="look-closer-at-one-row"></a>
<a id="use-it-in-ci"></a><a id="beyond-the-scorecard"></a><a id="scenarios"></a>

- [Reading the scorecard](https://diogoseca.github.io/timegym/docs/guides/reading-the-scorecard/):
  what each mark on the picture means, and how to save, print or plot a
  scorecard and read its table.
- [Your own model](https://diogoseca.github.io/timegym/docs/guides/your-own-model/):
  the built-in forecasters, scikit-learn regressors, a class of your own and
  what `predict` may return.
- [Classic forecasting methods](https://diogoseca.github.io/timegym/docs/guides/classic-methods/):
  ETS, ARIMA and Theta from StatsForecast as they are, statsmodels and sktime
  in a short class, and Hyndman and Athanasopoulos' textbook chapter by chapter.
- [Your own data](https://diogoseca.github.io/timegym/docs/guides/your-own-data/):
  cut your series into cases, test a model on them, and handle missing values
  and inputs known in advance.
- [Compare two models](https://diogoseca.github.io/timegym/docs/guides/compare-two-models/):
  which comparison to use, how to test each cell of the scorecard, and why a
  pooled average can disagree with the scorecard.
- [Use TimeGym in CI](https://diogoseca.github.io/timegym/docs/guides/use-in-ci/):
  fail a build on a broken forecast or on a model that got worse.
- [Run time and large models](https://diogoseca.github.io/timegym/docs/guides/run-time/):
  how long a run takes, and how to test a large pretrained model.
- [Upgrading](https://diogoseca.github.io/timegym/docs/guides/upgrading/):
  every old name and what replaces it, and the changes that do not warn.
- [Cite and license](https://diogoseca.github.io/timegym/docs/guides/cite/):
  the citation, its DOI, the manuscript and the data licenses.
- [Extend TimeGym](https://diogoseca.github.io/timegym/docs/concepts/extend/):
  every place that takes your own code or data.
- [Using TimeGym from an agent or a script](https://diogoseca.github.io/timegym/docs/guides/agents/):
  the calls, the text outputs and the common mistakes, on one page.

## Examples

Forecasting jobs on real public data, from the first model to a decision, with
TimeGym in the loop: a random forest that passes its backtest
[but cannot follow growth](https://diogoseca.github.io/timegym/examples/passenger-growth/),
a Bitcoin model whose 79% hit rate
[came from one input reaching into the future](https://diogoseca.github.io/timegym/examples/bitcoin/),
and the winner of
[a 50-model backtest](https://diogoseca.github.io/timegym/examples/best-of-fifty/)
that twenty others cannot be told apart from, once all 49 rivals are compared
together. The
[examples page](https://diogoseca.github.io/timegym/docs/examples/) shows all 22
with their results and says how to run them.

## Tutorials

| Group | Notebook | What it shows |
|---|---|---|
| Start | [Quick start](https://diogoseca.github.io/timegym/tutorials/01_quick_start/) | Two scorecards, last value against Ridge: each is blind where the other sees |
| | [Write and test a custom model](https://diogoseca.github.io/timegym/tutorials/02_custom_model/) | The six-line RepeatLast model, nearest analogues, real data |
| Find what breaks | [Faults, repairs and replay](https://diogoseca.github.io/timegym/tutorials/03_faults_repairs_and_replay/) | Four ways to break a correct forecast, a bug caught by a broken promise, replay |
| Shape the forecast | [Target transforms](https://diogoseca.github.io/timegym/tutorials/04_target_transforms/) | Why logs help when the swing grows with the level, and why exp(mean log) is too low |
| | [Reductions](https://diogoseca.github.io/timegym/tutorials/05_reductions/) | Recursive, direct and multioutput: when recursive errors compound |
| | [Multivariate forecasting](https://diogoseca.github.io/timegym/tutorials/06_multivariate_forecasting/) | Right numbers under the wrong series name; when extra history doesn't help |
| | [Real-data forecasts](https://diogoseca.github.io/timegym/tutorials/07_real_data_forecasts/) | No answer key: four origins, three baselines, a leakage check |
| Measure uncertainty | [Univariate uncertainty](https://diogoseca.github.io/timegym/tutorials/08_univariate_uncertainty/) | Same predictions, overconfident spread: which scores notice |
| | [Multivariate uncertainty](https://diogoseca.github.io/timegym/tutorials/09_multivariate_uncertainty/) | Scrambled pairings: every series right, joint risk gone |
| Stress-test | [Capability sweeps](https://diogoseca.github.io/timegym/tutorials/10_capability_sweeps/) | Three simple bets, and where each breaks as history and noise change |
| | [Composed and financial stresses](https://diogoseca.github.io/timegym/tutorials/11_composed_and_financial_stresses/) | A ladder of mechanisms, bad luck vs a bad model, a conversion bug |
| | [Joint financial uncertainty](https://diogoseca.github.io/timegym/tutorials/12_joint_financial_uncertainty/) | Assets that crash together, and the check that notices a lost link |

The tutorials run on CPU; the
[tutorials page](https://diogoseca.github.io/timegym/docs/tutorials/) lists the
question each one answers and how to run them.

<a id="scope-and-development"></a>

## Limitations

TimeGym tests forecasters; it does not fix them. It does not find the root
cause of a bug, repair a model, detect data leakage in general, or work out an
answer key for data you bring yourself: real data is scored against what
happened, and the checks that need a key say `UNSUPPORTED`. Panels and
hierarchies are out of scope for now, and a history with missing values is
refused unless your model reads gaps and you keep them ([Your own data](https://diogoseca.github.io/timegym/docs/guides/your-own-data/#missing-values-and-gaps)
says how to fill gaps without letting the future in).
[What TimeGym tests, and what it does not](https://diogoseca.github.io/timegym/docs/concepts/scope/)
draws the line in more detail.

## If you know the 2021 TimeGym

The 2021 preprint describes a prototype, and most answers found on the web
still describe it. Today's package works differently:

| In 2021 | Now |
| --- | --- |
| A forecasting debugging toolkit | A test of what a forecaster learns: it names what goes wrong, not why, and does not fix it |
| A matrix plot of results | `result.scorecard`: ten kinds of series at two noise levels, a 0 to 100 score each |
| sMAPE against the series without noise | A score against the answer key, the expected value of each future step; sMAPE is left out on purpose |
| `Pipeline()`, `.add(...)`, `.test()` | `Pipeline(model).run()`; `.add()` and `.test()` still work and warn |
| `strategy=` | `reduction=` |
| Three series per challenge | Ten series per kind of series and noise level; `instances=` sets how many |
| Missing values and anomalies among the challenges | Not generated; a history with missing values is refused, or kept with `missing="keep"` for a model that reads it |
| A pattern learned on synthetic series will be learned on real data | A synthetic test speaks only about the patterns it contains; your backtest says whether a model suits your data |

The [manuscript](https://github.com/diogoseca/timegym/releases/latest/download/timegym.pdf)
says what changed and why, and
[Upgrading](https://diogoseca.github.io/timegym/docs/guides/upgrading/) lists
every renamed call since 1.4.

## Cite

Cite the version you used. The DOI
[10.5281/zenodo.24139652](https://doi.org/10.5281/zenodo.24139652) always
resolves to the latest release, and Zenodo lists each version's own DOI.
To cite the paper, use version 2 of
[arXiv:2105.01404](https://arxiv.org/abs/2105.01404v2), given below.
[Cite and license](https://diogoseca.github.io/timegym/docs/guides/cite/) also
links the manuscript, a PDF attached to each GitHub release.

<!-- BEGIN GENERATED CITATION -->

```bibtex
@software{seca2026timegym,
  author = {Seca, Diogo},
  title = {{TimeGym: verification and diagnosis for forecasting pipelines}},
  year = {2026},
  version = {1.27.3},
  doi = {10.5281/zenodo.24139652},
  url = {https://github.com/diogoseca/timegym},
}
```

Seca, D. (2026). *TimeGym: verification and diagnosis for forecasting pipelines*
(Version 1.27.3) [Computer software]. https://doi.org/10.5281/zenodo.24139652

The paper (arXiv version 2, 2026):

```bibtex
@article{seca2026timegympaper,
  author = {Seca, Diogo},
  title = {{TimeGym: What Can Your Forecaster Learn, and What Is Broken?}},
  year = {2026},
  doi = {10.48550/arXiv.2105.01404},
  url = {https://arxiv.org/abs/2105.01404v2},
}
```

<!-- END GENERATED CITATION -->

## License

TimeGym is released under the
[MIT license](https://github.com/diogoseca/timegym/blob/main/LICENSE). The
example datasets keep their own licenses, some of which ask you to share
adapted versions under the same terms
([example data](https://diogoseca.github.io/timegym/examples/data/)).

## What is in this repository

| Folder | What it holds |
| --- | --- |
| [`timegym/`](https://github.com/diogoseca/timegym/tree/main/timegym) | The package. Every module is generated from the source notebooks; do not edit it by hand |
| [`source/`](https://github.com/diogoseca/timegym/tree/main/source) | The 15 source notebooks that are the package's code |
| [`tutorials/`](https://github.com/diogoseca/timegym/tree/main/tutorials) | The 12 tutorial notebooks |
| [`examples/`](https://github.com/diogoseca/timegym/tree/main/examples) | The 22 example notebooks, with their data samples and saved forecasts |
| [`docs/`](https://github.com/diogoseca/timegym/tree/main/docs) | The documentation pages |
| [`tests/`](https://github.com/diogoseca/timegym/tree/main/tests) | The test suite |
| [`tools/`](https://github.com/diogoseca/timegym/tree/main/tools) | Scripts that build the package from the notebooks, check the docs and make releases |
| [`paper/`](https://github.com/diogoseca/timegym/tree/main/paper) | The manuscript and its generated results |
| [`experiments/`](https://github.com/diogoseca/timegym/tree/main/experiments) | The studies behind the manuscript, with their saved records |

[Contributing](https://diogoseca.github.io/timegym/docs/contributing/) says how
to change the package and run the checks.

Made by [Diogo Seca](https://diogoseca.com/?utm_source=timegym&utm_medium=readme).
