"""Coverage of the bands a run's quantiles make: the shares inside, below and above, their intervals and verdicts."""
import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from timegym import Forecast, ForecastRun, LastValueForecaster, Pipeline, Scenario, cases_from_series
from timegym.diagnostics import Coverage, calibration, coverage
from timegym.metrics import _outside


class MeanWithBand:
    """The mean of the history, with quantiles from a normal curve of its spread: ``width`` times as wide,
    and ``shift`` spreads above the mean."""

    def __init__(self, width=1.0, shift=0.0, levels=(0.1, 0.5, 0.9)):
        self.width, self.shift, self.levels = width, shift, levels

    def fit(self, history):
        self.mean_, self.spread_ = history.mean().to_numpy(), history.std().to_numpy()
        return self

    def predict(self, future_index):
        point = np.tile(self.mean_, (len(future_index), 1))
        centre = point + self.shift * self.spread_
        quantiles = centre[:, :, None] + self.width * self.spread_[None, :, None] * norm.ppf(self.levels)
        return Forecast(future_index, point=point, quantiles=quantiles, levels=self.levels)


def noise_run(instances=30, **settings):
    return Pipeline(MeanWithBand(**settings)).run(["noise"], instances=instances, keep_data=True)


def band_run(observed, lower, upper, levels=(0.1, 0.9), manifests=None, contexts=None):
    """A run of one-step cases whose forecasts give the band from ``lower`` to ``upper`` around ``observed``."""
    cases = []
    for number, value in enumerate(observed):
        series = pd.Series(np.r_[np.zeros(5), value], name="y")
        manifest = None if manifests is None else manifests[number]
        context = None if contexts is None else contexts[number]
        cases += cases_from_series(series, origins=[5], horizon=1, name="y", manifest=manifest, context=context)
    forecasts = [Forecast(case.task.future_index, point=[[0.0]], quantiles=[[[low, high]]], levels=levels)
                 for case, low, high in zip(cases, lower, upper)]
    return ForecastRun.from_forecasts(cases, forecasts)


# --- What the readers saw: bands at 0.4, 1 and 2.5 times the right width ------------------------------

@pytest.mark.parametrize("width, verdict", [(0.4, "too narrow"), (1.0, "about right"), (2.5, "too wide")])
def test_bands_too_narrow_about_right_and_too_wide_get_their_verdicts(width, verdict):
    result = noise_run(width=width)
    found = result.coverage(cluster="seed")
    assert isinstance(found, Coverage)
    (row,) = found.table.to_dict("records")
    assert row["verdict"] == verdict
    assert (row["level"], row["lower"], row["upper"]) == (0.8, 0.1, 0.9)
    assert (row["values"], row["cases"], row["clusters"]) == (60 * 24, 60, 30)
    assert row["inside_low"] <= row["inside"] <= row["inside_high"]
    # The share inside is the mean of the interval_coverage metric: every case has 24 values.
    assert math.isclose(row["inside"], result.metrics["interval_coverage"].mean())


def test_misses_on_one_side_tell_an_off_centre_band_from_a_narrow_one():
    narrow = noise_run(width=0.4).coverage(cluster="seed").table.iloc[0]
    high = noise_run(shift=1.0).coverage(cluster="seed").table.iloc[0]
    low = noise_run(shift=-1.0).coverage(cluster="seed").table.iloc[0]
    assert narrow["below_low"] > 0.1 and narrow["above_low"] > 0.1  # misses on both sides
    assert (high["verdict"], low["verdict"]) == ("too high", "too low")
    assert high["below_low"] > 0.1 > high["above_high"]  # more below than promised, fewer above
    assert low["above_low"] > 0.1 > low["below_high"]


def test_each_band_of_several_quantiles_is_read_outermost_first():
    result = noise_run(levels=(0.05, 0.25, 0.5, 0.75, 0.95))
    found = result.coverage(cluster="seed")
    table = found.table
    assert table["level"].tolist() == [0.9, 0.5]  # not 0.8999999999999999
    assert table["lower"].tolist() == [0.05, 0.25] and table["upper"].tolist() == [0.95, 0.75]
    assert table["verdict"].tolist() == ["about right", "about right"]
    assert np.allclose(table["below"] + table["inside"] + table["above"], 1)
    per_case = found.per_case
    assert len(per_case) == 2 * len(result.cases)
    outer = per_case[per_case["level"] == 0.9]
    assert np.allclose(outer["inside"].to_numpy(), result.metrics["interval_coverage"].to_numpy())
    assert list(per_case.columns[:3]) == ["pattern", "noise", "seed"]  # the labels of result.metrics come first
    assert per_case.index.name == "case"


def test_inside_below_and_above_count_as_the_interval_coverage_metric_does():
    observed = [0.0, 1.0, -1.0, 2.0, -3.0, 0.5]
    lower = [-1.0, -1.0, -1.0, -1.0, -1.0, 1.0]
    upper = [1.0, 1.0, 1.0, 1.0, 1.0, 2.0]
    result = band_run(observed, lower, upper)
    per_case = result.coverage().per_case
    # 0 inside, 1 and -1 on an end (inside), 2 above, -3 below, 0.5 below the band from 1 to 2.
    assert per_case["inside"].tolist() == [1, 1, 1, 0, 0, 0]
    assert per_case["below"].tolist() == [0, 0, 0, 0, 1, 1]
    assert per_case["above"].tolist() == [0, 0, 0, 1, 0, 0]
    assert per_case["inside"].tolist() == result.metrics["interval_coverage"].tolist()
    below, above = _outside(np.array(observed), np.array(lower), np.array(upper))
    assert below.tolist() == [False, False, False, False, True, True]
    assert above.tolist() == [False, False, False, True, False, False]


def test_a_band_of_levels_not_symmetric_promises_its_own_shares():
    rng = np.random.default_rng(0)
    observed = rng.normal(size=40)
    result = band_run(observed, [norm.ppf(0.2)] * 40, [norm.ppf(0.9)] * 40, levels=(0.2, 0.9))
    row = result.coverage(interval_level=0.5).table.iloc[0]
    assert (row["level"], row["lower"], row["upper"]) == (0.7, 0.2, 0.9)


# --- The intervals: resampled cases, clusters and seeds -------------------------------------------------

def test_clusters_resample_together_and_the_counts_say_what_the_shares_rest_on():
    result = noise_run(instances=10)
    alone, together = result.coverage(), result.coverage(cluster="seed")
    assert (alone.cases, alone.clusters, alone.values) == (20, None, 480)
    assert (together.cases, together.clusters) == (20, 10)
    first, second = alone.table.iloc[0], together.table.iloc[0]
    assert first["inside"] == second["inside"] and (first["clusters"], second["clusters"]) == (20, 10)
    # The two noise levels repeat each seed's shares exactly, so resampled alone the interval is too narrow.
    width = lambda row: row["inside_high"] - row["inside_low"]
    assert width(second) > 1.2 * width(first)
    assert "from 20 cases in 10 clusters by seed" in str(together)


def test_interval_depends_on_seed_and_interval_level_only_as_it_should():
    result = noise_run(instances=10)
    first, again = result.coverage(seed=3).table.iloc[0], result.coverage(seed=3).table.iloc[0]
    assert first.equals(again)
    other = result.coverage(seed=4).table.iloc[0]
    ends = ["below_low", "below_high", "inside_low", "inside_high", "above_low", "above_high"]
    assert other["inside"] == first["inside"] and other[ends].tolist() != first[ends].tolist()
    narrow = result.coverage(seed=3, interval_level=0.5).table.iloc[0]
    assert first["inside_low"] < narrow["inside_low"] <= narrow["inside_high"] < first["inside_high"]
    assert "with 50% intervals" in str(result.coverage(interval_level=0.5))


def test_too_few_cases_or_clusters_to_tell():
    result = noise_run(instances=5)
    found = result.coverage(cluster="seed")  # 5 clusters; six are needed at 0.95
    row = found.table.iloc[0]
    assert found.units_needed == 6 and row["verdict"] == "too few to tell"
    assert np.isnan(row["inside_low"]) and not np.isnan(row["inside"])
    assert "A verdict needs at least 6 clusters" in str(found)
    assert result.coverage().table.iloc[0]["verdict"] != "too few to tell"  # 10 cases on their own
    assert result.coverage(cluster="seed", interval_level=0.5).units_needed == 2


@pytest.mark.parametrize("bad", [True, 0, 1, 1.5, float("nan"), "0.95"])
def test_interval_level_must_be_between_0_and_1(bad):
    result = band_run([0.0] * 6, [-1.0] * 6, [1.0] * 6)
    with pytest.raises(ValueError, match="interval_level must be a number between 0 and 1"):
        result.coverage(interval_level=bad)


# --- by= reads the labels and keys that compare reads ----------------------------------------------------

def test_by_pattern_noise_and_lists_give_one_row_per_group_and_band():
    result = Pipeline(MeanWithBand(levels=(0.05, 0.25, 0.5, 0.75, 0.95))).run(
        ["noise", "random_walk"], instances=10, keep_data=True)
    by_pattern = result.coverage(by="pattern", cluster="seed")
    table = by_pattern.table
    assert table["group"].tolist() == ["noise", "noise", "random_walk", "random_walk"]
    assert table["level"].tolist() == [0.9, 0.5, 0.9, 0.5]
    assert table["clusters"].tolist() == [10] * 4 and table["cases"].tolist() == [20] * 4
    # Fitted to noise, the band misses a random walk that wanders away from the mean of its history.
    assert table.loc[2, "verdict"] == "too narrow" and table.loc[2, "inside"] < 0.8
    text = str(by_pattern)
    assert "pattern noise, 90% (0.05 to 0.95)" in text and "pattern random_walk, 50% (0.25 to 0.75)" in text
    cells = result.coverage(by=["pattern", "noise"])
    assert len(cells.table) == 8 and cells.table.loc[0, "group"] == ("noise", "Low noise")
    assert cells.by == ("pattern", "noise")
    assert "pattern random_walk, noise High noise, 90% (0.05 to 0.95)" in str(cells)
    with pytest.raises(TypeError, match="by must name a label"):
        result.coverage(by=[])


def test_by_and_cluster_read_manifest_and_context_keys_of_your_own_data():
    rng = np.random.default_rng(1)
    observed = rng.normal(size=24)
    manifests = [{"store": f"store {i % 3}"} for i in range(24)]
    contexts = [{"region": "north" if i % 2 else "south"} for i in range(24)]
    result = band_run(observed, [-1.2816] * 24, [1.2816] * 24, manifests=manifests, contexts=contexts)
    by_region = result.coverage(by="region", cluster="store")
    assert by_region.table["group"].tolist() == ["south", "north"]
    assert by_region.table["clusters"].tolist() == [3, 3]
    assert by_region.table["verdict"].tolist() == ["too few to tell"] * 2
    assert "12 values from 12 cases" not in str(by_region)  # both rows rest on the same numbers
    with pytest.raises(ValueError, match="no label, manifest key or context key 'pattern'"):
        result.coverage(by="pattern")


# --- What it reads, and the messages when there is nothing to read ----------------------------------------

def test_point_forecasts_only_say_what_coverage_needs():
    result = Pipeline(LastValueForecaster()).run(["noise"], instances=3, keep_data=True)
    with pytest.raises(ValueError) as caught:
        result.coverage()
    message = str(caught.value)
    assert "none of the run's 6 cases has a band to read (6 gave a point forecast only)" in message
    assert "quantiles=..., levels=(0.1, 0.5, 0.9)" in message and "np.quantile" not in message


def test_sample_paths_without_quantiles_say_how_to_add_them():
    case = Scenario("white_noise", history_length=30, horizon=6, seed=0).generate()
    samples = np.random.default_rng(0).normal(size=(50, 6, 1))
    one_level = Forecast(case.task.future_index, point=np.zeros((6, 1)), quantiles=np.zeros((6, 1, 1)),
                         levels=(0.5,))
    run = ForecastRun.from_forecasts([case, case], [Forecast(case.task.future_index, samples=samples), one_level])
    with pytest.raises(ValueError) as caught:
        run.coverage()
    message = str(caught.value)
    assert "(1 gave sample paths but no quantiles; 1 gave quantiles at one level only)" in message
    assert "quantiles=np.moveaxis(np.quantile(samples, levels, axis=0), 0, -1)" in message


def test_crashed_and_point_only_cases_are_left_out_and_counted():
    cases = [Scenario("white_noise", history_length=30, horizon=6, seed=seed).generate() for seed in range(8)]
    model = MeanWithBand()
    forecasts = [model.fit(case.task.history).predict(case.task.future_index) for case in cases[:6]]
    forecasts += [None, np.zeros(6)]  # nothing recorded, and a point forecast only
    run = ForecastRun.from_forecasts(cases, forecasts)
    found = run.coverage()
    assert (found.cases, found.skipped, found.values) == (6, 2, 36)
    assert "(2 cases left out: no band to read)" in str(found)
    assert found.per_case.index.tolist() == list(range(6))


def test_a_run_that_dropped_its_data_or_something_else_is_refused():
    dropped = Pipeline(MeanWithBand()).run(["noise"], instances=2)
    with pytest.raises(ValueError, match=r"Run it again with keep_data=True"):
        dropped.coverage()
    with pytest.raises(TypeError, match="coverage takes a ForecastRun"):
        coverage(dropped.report)


def test_print_and_repr_read_plainly():
    found = noise_run(width=0.4).coverage(cluster="seed")
    lines = str(found).splitlines()
    assert lines[0] == "Coverage of 1,440 values from 60 cases in 30 clusters by seed, with 95% intervals"
    assert lines[1] == ("  A band from the 0.1 to the 0.9 quantile should have 10% of the values below it, "
                        "80% inside and 10% above.")
    assert lines[2].split() == ["below", "inside", "above", "verdict"]
    assert lines[3].startswith("  80% (0.1 to 0.9)  ") and lines[3].endswith("  too narrow")
    assert repr(found) == "Coverage(too narrow: 1; 1,440 values)"


def test_calibration_keeps_its_numbers_after_sharing_its_resampling():
    rng = np.random.default_rng(0)
    truth = rng.uniform(0.05, 0.95, 600)
    outcomes = (rng.random(600) < truth).astype(float)
    cal = calibration(outcomes, truth, seed=2)
    # The slope's interval before coverage shared calibration's resampling.
    assert f"{cal.slope_interval[0]:.6f} {cal.slope_interval[1]:.6f}" == "0.943112 1.291869"


def test_every_step_of_every_series_counts_once_and_the_method_passes_its_settings_on():
    days = pd.date_range("2024-01-01", periods=40, freq="D")
    rng = np.random.default_rng(2)
    table = pd.DataFrame({"north": rng.normal(size=40), "south": rng.normal(size=40)}, index=days)
    cases = cases_from_series(table, origins=[20, 25, 30, 35], horizon=5, name="two")
    z = norm.ppf([0.1, 0.5, 0.9])
    forecasts = [Forecast(case.task.future_index, point=np.zeros((5, 2)),
                          quantiles=np.broadcast_to(z, (5, 2, 3)).copy(), levels=(0.1, 0.5, 0.9))
                 for case in cases]
    run = ForecastRun.from_forecasts(cases, forecasts)
    found = run.coverage(interval_level=0.5, seed=1)
    assert (found.values, found.cases) == (4 * 5 * 2, 4)
    assert found.per_case["values"].tolist() == [10] * 4
    assert found.table.equals(coverage(run, interval_level=0.5, seed=1).table)
    assert list(found.per_case.columns[:2]) == ["kind", "origin"]
