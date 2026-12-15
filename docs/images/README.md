# Documentation images

The figures shown in the project README and on the documentation site. Each
section says what draws it; redraw a figure there, never by hand.

## Alignment preview

`alignment-demo.png` is saved by the index-shift section of
[`03_faults_repairs_and_replay.ipynb`](../../tutorials/03_faults_repairs_and_replay.ipynb)
(cell `05-alignment-plot`): a seasonal forecast with its dates shifted by one
step, against the dates asked for. It is shown in the project README. Run that notebook to
refresh it.

## Scorecard preview

`scorecard.png` is the scorecard of `LastValueForecaster`, drawn by
[`tools/readme_figures.py`](../../tools/readme_figures.py). It is the first
picture on the home page and in the README, so the script saves it with 256
colours: it looks the same at a third of the size.

```bash
python tools/readme_figures.py
```

[13 · Scorecard](../../source/13_scorecard.ipynb) explains how it is built.

## README figures

`readme-trend-forecasts.png` and `readme-trend-errors.png` show the output of
the README's "Look closer at one row". Redraw both after a
plotting change with
[`tools/readme_figures.py`](../../tools/readme_figures.py):

```bash
python tools/readme_figures.py
```

## Example gallery pictures

The files in `examples/` are the pictures on the cards of the
[examples page](../examples.md). Each is one plot of the example notebook with
the same name, the cell named in that notebook's
`metadata.timegym.gallery_figure`, copied out by
[`tools/example_figures.py`](../../tools/example_figures.py):

```bash
python tools/example_figures.py
```

Run it after executing an example; `--check` reports a picture that no longer
matches its notebook.
