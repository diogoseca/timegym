# Contributing

## Set up

Clone the repository, make a virtual environment and install TimeGym from the
clone with everything the checks need:

```bash
git clone https://github.com/diogoseca/timegym.git
cd timegym
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,docs,notebooks,examples,release]'
```

Use a Python version that TimeGym supports; [Releasing](release.md) gives the
range. `.[dev]` alone is enough to change the package and run its tests. The
other extras build the documentation site (`docs`, without which
`tests/test_docs_hooks.py` is skipped), run the notebooks (`notebooks` and
`examples`) and check the built package (`release`). The commands on this page
assume the environment is active, so `python` is the one in `.venv`.

## Change the library in its source notebook

All 26 modules under `timegym/` are generated from the 15 source notebooks
listed in [the source map](../source/source-map.json). Edit the implementation
cells there, the ones marked `#| export`; expand collapsed cells when needed.
Keep explanatory examples beside the implementation. The 12 tutorials in
`tutorials/` import the package the way a user would and demonstrate its use.

```bash
# Save notebook edits first: the exporter reads saved files.
python tools/export_notebooks.py          # write timegym/*.py from the notebooks
python tools/export_notebooks.py --check  # confirm nothing drifted; CI runs this
python -m pytest tests/test_contracts.py  # the tests of the module you changed
```

Do not edit generated modules; the next export replaces them. The [build guide](../tools/README.md) gives the directives, ownership rules and what check mode compares.

To find the cell that defines a function, search the generated package, then
read the nearest line starting with `# %%` above the definition. It names the
notebook and the cell id:

```bash
grep -rn "def cases_from_series" timegym/   # prints timegym/contracts.py and a line number
```

Above that line in `timegym/contracts.py`, the nearest `# %%` line reads
`# %% ../source/08_forecast_contracts.ipynb #cases-from-series`, so the code to
edit is the cell with id `cases-from-series` in
`source/08_forecast_contracts.ipynb`.

Tests are plain pytest files in `tests/`, not notebook cells. Add or extend a
test in the file for the module you change, such as `tests/test_contracts.py`
for `timegym/contracts.py`; run that file while you work and the whole suite
before the pull request.

Within a chapter, restart and Run All after implementation edits so the development
bindings and nearby experiments use the new definitions. To use a change from
another chapter, save and export first,
then restart the dependent kernel so imports load the updated package. Export
reads saved source cells, not kernel state or stored outputs.

## Verify notebooks and plots

Run each notebook you changed in a fresh kernel with the checker the
[source guide](../source/README.md#execute-and-review) describes, and save its
outputs with `--write`, for example
`python tools/check_notebooks.py source/08_forecast_contracts.ipynb --write`.
Commit the notebooks with those outputs: the documentation site shows them. CI
runs every notebook. Successful execution does not
prove that labels, scales or explanations are useful, so inspect the rendered
plots and explanations. Seeded results are reproducible within an environment,
while numerical and rendering versions can affect output. Use discrete markers
for point predictions and observations, distinguish conditional references from
realized futures, and label marginal intervals separately from joint paths.
Keep seeds explicit, use local data, and preserve uncertainty caveats. Keep
implementation cells exportable and demonstration cells unmarked.

Source notebooks [14](../source/14_controlled_processes.ipynb) and
[15](../source/15_joint_processes.ipynb) explain and build the univariate and
joint stress generators that tutorials 11 and 12 use.

## Add a kind of series

Start outside the package. A kind of series of your own, written as a
`Pattern`, is scored beside the built-in rows without any change to TimeGym, as
[Extend TimeGym](concepts/extend.md) shows. Build one into TimeGym only when it
belongs in every user's scenario list or scorecard, and open an issue first: a
new scorecard row changes every model's overall score.

TimeGym has three places for a built-in kind of series. Each is written in one
source notebook and listed in one registry:

| What you add | Source notebook | Registry | Answer-key test to copy |
|---|---|---|---|
| A scenario kind whose answer key has a closed form, such as `ar1` | [01 · Synthetic data](../source/01_synthetic_data.ipynb), for `timegym/scenarios.py` | `_DEFAULTS`, its parameters and their defaults; its series is drawn in `Scenario.generate` and named in `scenario_label` | `test_conditional_mean_and_full_covariance_against_independent_simulation` in `tests/test_references.py` |
| A composed or financial process, such as `garch` | [14 · Controlled processes](../source/14_controlled_processes.ipynb), for `timegym/_process_common.py` and `timegym/processes.py`, and [15 · Joint controlled processes](../source/15_joint_processes.ipynb) for several linked series | `_PROCESS_REGISTRY`: its defaults, the builders for one series and for several, and a label | `test_analytic_moments_match_conditional_simulation` in `tests/test_controlled_processes.py` |
| A row of the scorecard | [13 · Scorecard](../source/13_scorecard.ipynb), for `timegym/grid.py` and `timegym/scorecard.py` | `PATTERNS` (or `MORE_PATTERNS` for a row asked for by name), with the row's own model family as `attainable_by`, and its attainable scores in `_ATTAINABLE` | the scorecard tests in `tests/test_scorecard.py` |

1. Write the generator and its answer key in the owning notebook's `#| export`
   cells, register it, and export. The answer key is the distribution of the
   future given the history: its mean and variance, or a sampler, computed
   without the future values. Record what it assumes in the case's
   `conditioning`, as the existing kinds do (for example that the generator's
   parameters are known and no future value is used).
2. Test the answer key against simulation. Continue the history many times,
   with code written for the test rather than the generator's own where you
   can, and check that the simulated means and covariances match the answer
   key within sampling error, as the test in the table does. For a scenario
   kind or a process, the same test file also checks that a seed and a saved
   manifest give the same series again and that bad parameters are refused;
   add the new kind to those tests.
3. Describe it for users: its parameters on
   [Scenarios and references](api/scenarios.md) or
   [Composed and joint processes](api/processes.md), what it tests in
   [Synthetic scenarios](stress-cases.md), its equations in
   [Scenario equations](scenario-equations.md), and a row on the
   [capability map](concepts/capability-map.md).
   `tests/test_docs_catalogue.py` fails when a family in `CORE_KINDS` or
   `PROCESS_KINDS` has no row on the map. A scorecard row also goes under
   [The grid](api/scorecard.md#the-grid); run `python tools/attainable_table.py`
   and store the table it prints as `_ATTAINABLE` in the scorecard notebook.
4. Add a note under `## Unreleased` in `CHANGELOG.md`, as
   [Open a pull request](#open-a-pull-request) describes.

## Add an example

An example is a notebook in `examples/` that does a forecasting job on real
public data with TimeGym in the loop. It reports what happened when it ran: if
the result is not the one you planned to show, change the story, not the
numbers.

1. Add the dataset as [Example data](../examples/data/README.md#add-a-dataset)
   describes: a license that allows sharing a sample with credit, a record in
   `datasets.json`, a reader in `example_data.py` and a small committed sample.
2. Write the notebook so that it reads only that sample, runs in about a minute
   or less, and protects each number its text quotes with an `assert`. Name
   the file after the problem, set `metadata.timegym.role` to `example`, and
   name the code cell whose plot goes on the gallery card in
   `metadata.timegym.gallery_figure`.
3. Execute it with `python tools/check_notebooks.py examples/<name>.ipynb --write`,
   then run `python tools/example_figures.py` to copy that plot to
   `docs/images/examples/`.
4. List it in the `Examples` section of `mkdocs.yml`, as a card on the
   [examples page](examples.md) and in the table of the
   [examples guide](../examples/README.md). `tests/test_examples.py` keeps the
   three in step with the folder and checks the data records and pictures.

An example whose model is too large to run in the checks runs it once and
commits the forecasts under `examples/forecasts/`, described in
[Saved forecasts](../examples/forecasts/README.md). The notebook reads them
and keeps the code that made them, as
[the ready-made model example](../examples/ready-made-model.ipynb) does.

## Check the documentation site

```bash
python -m mkdocs build --strict
python tools/check_site_links.py site
```

`--strict` checks Markdown links but not the HTML rendered from notebooks; the
link checker covers both. Notebook links are written relative to the notebook's
own folder, and `tools/docs_hooks.py` points them at the built pages, or at
GitHub for files the site does not render. The tutorial groups are listed in
`mkdocs.yml`, the README, the [tutorials guide](../tutorials/README.md) and the
[tutorials page](tutorials.md); `tests/test_docs_navigation.py` keeps the four
in step.

Each API page ends with a Signatures section that
mkdocstrings generates from the docstrings. The
docstrings live in the source notebooks, so edit the owning
notebook and export it; never edit `timegym/*.py`. Members without a docstring
are left out of the page, so `tests/test_docs_signatures.py` fails when a public
class, method, property or function lacks one, or when a public name in the
[API overview](reference.md) has no `:::` directive on the page its row links
to. The [capability map](concepts/capability-map.md) is checked by
`tests/test_docs_catalogue.py` against the scenario families, the diagnostics
catalogue and the tutorials it links.

## Preserve the scientific contract

New scenarios require explicit conditioning assumptions and independent
conditional-simulation checks, as [Add a kind of series](#add-a-kind-of-series)
describes. New metrics require hand-computable fixtures and
shape validation. New statistical diagnostics must declare their null, unit of
replication, calibration method and multiplicity policy. Keep false alarms and
negative results in the study artifacts.

The three studies are specified in `experiments/protocol.json`,
`experiments/protocol-v2.json` and `experiments/protocol-v3.json`. Change protocol
and artifact versions deliberately when an experiment changes; do not tune
thresholds or choose seeds after seeing evaluation results. Regenerate tables and
figures from results, then run `python paper/build_standalone.py`.
The standalone is generated from `main.tex`, `references.bib`, result fragments,
and vector scenes. Run `python paper/build_standalone.py --check` to detect
drift without rewriting it; CI runs this check beside the package export check.

## Before you open a pull request

This is the list of checks CI runs on every pull request
(`.github/workflows/checks.yml`), grouped as CI groups them.
`tests/test_contributing.py` fails when CI runs a command this list leaves out.
Run the first three groups for every change, and the others when your change
reaches what they check.

```bash
# Package source, manuscript and citation
python tools/export_notebooks.py --check
python paper/build_standalone.py --check
python tools/sync_citation.py --check
python tools/attainable_table.py --check

# Tests and the quick start
python -m pytest
python examples/quickstart.py

# Documentation site
python -m mkdocs build --strict
python tools/check_site_links.py site

# Notebooks: run the ones you changed with --write (see above); CI runs them all
python tools/check_notebooks.py

# The built package, installed in an environment of its own
python -m build
python -m twine check dist/*
python3 -m venv /tmp/timegym-wheel
/tmp/timegym-wheel/bin/python -m pip install dist/*.whl
/tmp/timegym-wheel/bin/python -I tools/smoke_installed.py --report wheel-report.json
/tmp/timegym-wheel/bin/python -I examples/reproduce_report.py wheel-report.json --require-same-environment

# The manuscript, when paper/ or CITATION.cff changes (needs LaTeX)
(cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build timegym.tex)

# The studies, when experiments/ or the code they use changes, in the
# Python 3.13 environment of the study guide (experiments/README.md)
python -m experiments.run_study --output /tmp/timegym-study
python -m experiments.run_supplement --output /tmp/timegym-supplement
python -m experiments.run_followup --output /tmp/timegym-followup
python -m experiments.run_addendum --output /tmp/timegym-addendum
```

CI also renders the study runs and checks that the conclusions the paper states
still hold in them (the `research-smoke` job), runs the tests on the oldest and
newest supported Python and on an older set of NumPy, pandas, SciPy,
scikit-learn and Matplotlib versions (the `compatibility` job), runs the tests
and the guide that use StatsForecast, statsmodels and sktime with those
libraries installed (the `other-libraries` job), and checks the installed
package on Linux, macOS and Windows. A check that passes on your
machine does not show that it passes on another system or Python version.

## Open a pull request

1. Work on a branch, in your own fork if you cannot push to the repository.
2. For any change a user of the package would notice, add a note under
   `## Unreleased` at the top of `CHANGELOG.md`, in the style of the entries
   below it. Put it under `### Added`, `### Changed`, `### Deprecated`,
   `### Removed` or `### Fixed`, in that order, and add the heading if it is
   not there yet. A note is optional for documentation, paper and tooling
   changes.
3. Do not edit `__version__` in source notebook 12, the version and date in
   `CITATION.cff` or the version headings in `CHANGELOG.md`: the release
   workflow writes them.
4. Run [the checks above](#before-you-open-a-pull-request).
5. In the description, say what changes for a user and whether the change is a
   fix (a bug in the package), a feature (something new the package can do) or
   neither (documentation, paper, tests or tooling). The pull request template
   asks for these. The maintainer then sets the `fix` or `feature` label, or
   none, since GitHub lets only people with triage or write access label a
   pull request. The label decides whether merging makes a release and which
   version number it gets, as [Releasing](release.md) explains. The `bug` and
   `enhancement` labels belong to issues and do not count.

## Report a problem

Start with the [quick start](../tutorials/01_quick_start.ipynb) and the [tutorials](tutorials.md).
Then open an [issue](https://github.com/diogoseca/timegym/issues/new/choose) and
pick the form that fits: a bug report, a feature or new kind of series, or a
question. For a diagnostic failure, include the JSON report
(`result.save("report.json")`), exact package versions, model configuration,
scenario manifest and seed. Avoid including private training data or
credentials. Report a security problem privately, as the
[security policy](https://github.com/diogoseca/timegym/blob/main/SECURITY.md)
describes.
