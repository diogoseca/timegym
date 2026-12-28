# TimeGym manuscript

`main.tex` is the editable manuscript. The generated result fragments contain tables and narrative derived from saved study records; do not edit their numbers by hand. `references.bib` is the single bibliography source, and `claims.md` links each substantive claim to its evidence and boundary. The historical manuscript and source are available from [arXiv:2105.01404v1](https://arxiv.org/abs/2105.01404v1).

To rerun Study 1 or Study 2, follow [the study guide](../experiments/README.md): it creates the recorded Python 3.13 environment from `requirements-study.txt`, writes each new record to a fresh directory and compares it with the frozen one. The same guide gives the commands, the records and the deviations of Study 3, whose plan was fixed before it ran.

To render the frozen evidence without rerunning the studies, use the study
guide's render commands. Verify the generated single-file build
without rewriting it with `.venv/bin/python paper/build_standalone.py --check`.
The builder uses only the Python standard library. It reads the version and
date from the root `CITATION.cff` and stamps them into the standalone title
block; keep that file beside `paper/` when building an extracted source archive.
See the [release guide](../docs/release.md) for tag-driven PDF publication and
Zenodo setup. The builder's bibliography renderer
accepts the braced, one-field-per-line entries in `references.bib`, sorts by
author and title like `plain`, and links titles to their canonical identifiers.
Unsupported bibliography syntax or missing cited entries fails the build.

Rendering consumes saved records; it does not rerun experiments. The standalone output, `timegym.tex`, includes the generated tables and bibliography, so the single-file standalone build needs no additional source files or BibTeX pass. Compile `main.tex` from this directory using LaTeX, BibTeX, and two further LaTeX passes (`plain` bibliography style).

To compile the standalone PDF, run `latexmk -pdf -outdir=build timegym.tex` from this directory. It needs latexmk, the standard LaTeX and TikZ packages, and the cm-super fonts; MacTeX includes them all, and on Debian or Ubuntu they are `apt-get install latexmk texlive-latex-recommended texlive-pictures texlive-fonts-recommended cm-super`. Without cm-super the T1-encoded fonts fall back to Metafont bitmaps, which can fail to build. The `paper` job in the checks workflow compiles the same file when `paper/`, `CITATION.cff` or the workflow changed, and on every release, and uploads `timegym.pdf` as the `paper-pdf` artifact.

Study 1 exports one scientific figure in both PNG and vector PDF under `figures/`:

- `capability-curves`: mean-reference MSE across three innovation scales, five scenario families, and three unmodified models. Curves are descriptive means over 16 cases; panel scales differ. `capability-summary.csv` includes the means and seed-level intervals, and for each row the unavoidable error and the 0 to 100 score that the manuscript's capability table prints at the lowest and highest scale.

The manuscript embeds fifteen vector figures, designed at print width. `FIGURES` in
`render_figures.py` lists them in order with the module that builds each one and the files it reads:

1. [One error, three causes](figures/paper-causes.svg): the same expected squared error from bad luck, a wrong model and a bug.
2. [Scorecard](figures/paper-scorecard.svg): the package scorecard of the quick start's Ridge pipeline (`Pipeline(window_length=24)` with `StandardScaler` and `Ridge(alpha=1.0)`), redrawn in print style with the scorecard defaults. Every number and label is read from the `Scorecard` object.
3. [How far ahead can anyone see?](figures/paper-horizon.svg): the exact answer key, its 90% band and the unavoidable error by step ahead.
4. [Four bugs](figures/paper-bugs.svg): the saved forecasts of one Study 2 case under each planted bug.
5. [What each check sees](figures/paper-check-matrix.svg): the share of cases each check flags in Studies 1 and 2, with the clean controls and the exploratory answer-key alarm.
6. [Generated bugs](figures/paper-mutants.svg): which check caught which bug in Study 3.
7. [Detection curves](figures/paper-detection-curves.svg): the two alarms at every level up to 10%.
8. [The broken loop wins](figures/paper-repair.svg): the random walk with drift, where correcting the algorithm raises the error.
9. [Sampled futures](figures/paper-dependence.svg): paths before and after each step is shuffled, and how three scores respond.
10. [Other learners](figures/paper-learners.svg): the shift response of each clean pipeline and the bugs caught.
11. [Many checks](figures/paper-measurement.svg): suites flagged by three rules, and the errors of the margin verdict.
12. [Ten forecasters next to the right model](figures/paper-ranges.svg): each low-noise score with its range.
13. [Same loss, different repair](figures/paper-split.svg): the points each model loses, split into estimation error and the wrong model.
14. [Spectral bound](figures/paper-bound.svg): the bound divided by the exact unavoidable error.
15. [Every score](figures/paper-models.svg): all twenty cells of the ten forecasters and the right model, in the appendix.

The palette (`figure_common.py`) stays apart under simulated protanopia, deuteranopia and
tritanopia. No figure relies on color alone: every series also has its own marker, line style,
texture or printed label. Keep both properties when you add a figure.

`render_figures.py` generates editable SVGs, PNG previews, and self-contained
TikZ scenes from shared plotted coordinates; TikZ type is set by the document. It computes the
illustrations (figures 1 to 3 and the paths of figure 9) as it draws them; study results are read from
the saved records and checked against their raw cases or manifests. It does not change
either study protocol or numerical results. The
[figure provenance record](figures/paper-figure-provenance.json) records the
inputs, seeds, plotted values, settings, and file fingerprints; each figure's
entry has an `inputs_sha256` record of its own inputs.

`render_figures.py --only NAME [NAME ...]` renders only the named figures (for
example `--only paper-scorecard`). It replaces those figures' entries in the
existing provenance record and leaves the other entries and the top-level
`inputs_sha256` unchanged. The partial render exists because not every figure
reproduces byte for byte on every platform: Matplotlib PNG bytes differ between
operating systems even when the SVG and TikZ are identical. A partial render updates one figure without rewriting the
others.

`main.tex` inputs these scenes; `build_standalone.py` regenerates
`timegym.tex` with their complete vector commands and the bibliography.
The single-file standalone build therefore needs no external images, raster
fallbacks, or SVG conversion tools. Edit the inputs and rerun the builder;
changes made directly to the generated file are overwritten.
The SVG files are separate, editable assets for websites, slides and submission
workflows.

The studies retain clean false alarms, missed defects, negative controls, and paired repair effects. Study 1 reverses selected output corruptions. Study 2 changes implementation branches inside a fitted recursive model and compares complementary diagnostic rules. Study 3 repeats that comparison on mutants generated by a tool and with other learners, and reports two designs that did not work. Its follow-up repeats the learner study with a network that finishes training and says how much of each forecaster's avoidable error more data would remove. Repairs are specified by the experimenter; automatic cause identification and repair discovery are outside the claim. For its covariance conditions, Study 2 reports a declared four-check Holm family; other exploratory comparisons are not covered by that guarantee. See [the claim ledger](claims.md) and [publication strategy](publication-strategy.md).

The [source notebooks](../source/README.md) export the package and the
[tutorials](../tutorials/README.md) explain its
methods, including univariate and joint multivariate
uncertainty. They are teaching examples with their own seeds and smaller studies,
not additional empirical results in this manuscript. Install `.[notebooks]` and
run `python tools/export_notebooks.py --check` and then
`python tools/check_notebooks.py` from the repository root to verify source
parity and execute every source notebook and tutorial in a fresh kernel. Their source and saved
outputs accompany the source distribution. The original notebooks are
preserved in Git at the [v1.4.0 tag](https://github.com/diogoseca/timegym/tree/v1.4.0/source/archive) and are not part of
execution or the source distribution.
