"""The record of tries: earlier forecasters on the same cases join a comparison, and held-out dates warn on reuse."""

import json
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import pytest

import timegym
import timegym.tries
from timegym import (
    CaseResult,
    ForecastRun,
    HeldOutReuseWarning,
    LastValueForecaster,
    MeanForecaster,
    Pipeline,
    TestReport,
    cases_from_series,
    compare_reports,
    hold_out,
    track_tries,
)


@pytest.fixture(autouse=True)
def no_record_left_behind():
    yield
    record = timegym.tries._active_record()
    if record is not None:
        record.stop()


def report(values, *, model=None):
    """A report with one ``mae`` per case, on the same ten-odd cases every time."""
    cases = [
        CaseResult("case", None, [], {"mae": float(value)}, {"case": index})
        for index, value in enumerate(values)
    ]
    return TestReport(cases, {} if model is None else {"model": model})


def noisy(n, seed):
    return 5.0 + np.random.default_rng(seed).normal(0.0, 1.0, n)


class Average:
    """The average of the last ``days`` values."""

    def __init__(self, days):
        self.days = days

    def fit(self, history):
        self.level_ = float(np.asarray(history, dtype=float).ravel()[-self.days :].mean())
        return self

    def predict(self, dates):
        return np.full(len(dates), self.level_)


@pytest.fixture
def walk():
    values = np.random.default_rng(3).normal(size=160).cumsum()
    return pd.DataFrame({"y": values}, index=pd.date_range("2020-01-01", periods=160, freq="D"))


def test_earlier_tries_count_as_if_compared_in_one_call(tmp_path):
    base = report(noisy(60, 0))
    ideas = [report(noisy(60, seed), model=f"idea {seed}") for seed in (1, 2, 3)]
    together = compare_reports(ideas, base, metric="mae")  # no record: one call with all three
    alone = compare_reports(ideas[0], base, metric="mae")

    track_tries(tmp_path / "tries.jsonl")
    one_at_a_time = [idea.compare(base, metric="mae") for idea in ideas]
    assert [c.tries for c in one_at_a_time] == [1, 2, 3]
    assert one_at_a_time[0].table.loc[0, "p_value"] == alone.table.loc[0, "p_value"]
    last = one_at_a_time[-1].table.loc[0, "p_value"]
    assert last == together.table.loc[2, "p_value"]
    assert one_at_a_time[-1].table["tries"].tolist() == [3]
    assert "counts 3 tries on these cases" in str(one_at_a_time[-1])


def test_without_a_record_nothing_changes():
    comparison = report(noisy(40, 1)).compare(report(noisy(40, 0)), metric="mae")
    assert comparison.tries is None and comparison.notes == ()
    assert "tries" not in comparison.table.columns
    assert "counts" not in str(comparison)


def test_the_same_results_again_count_once(tmp_path, walk):
    record = track_tries(tmp_path / "tries.jsonl")
    cases = cases_from_series(walk, origins=range(60, 150, 3), horizon=3)
    base = Pipeline(LastValueForecaster()).run(cases=cases)
    for _ in range(2):  # a notebook run again from the top
        idea = Pipeline(Average(5), name="5 days").run(cases=cases)
    assert idea.compare(base, metric="mae").tries == 1
    table = record.tries
    assert table["forecaster"].tolist() == ["LastValueForecaster", "5 days"]
    assert table["runs"].tolist() == [1, 2]
    assert "2 tries on 1 set of cases" in repr(record)


def test_other_cases_are_other_tries(tmp_path, walk):
    track_tries(tmp_path / "tries.jsonl")
    early = cases_from_series(walk, origins=range(60, 100, 3), horizon=3)
    late = cases_from_series(walk, origins=range(100, 150, 3), horizon=3)
    Pipeline(Average(5), name="5 days").run(cases=early)
    base = Pipeline(LastValueForecaster()).run(cases=late)
    idea = Pipeline(Average(9), name="9 days").run(cases=late)
    assert idea.compare(base, metric="mae").tries == 1


def test_a_try_without_the_metric_is_named_not_counted(tmp_path):
    track_tries(tmp_path / "tries.jsonl")
    base = report(noisy(30, 0))
    other = TestReport(
        [CaseResult("case", None, [], {"mse": 1.0}, {"case": i}) for i in range(30)], {"model": "x"}
    )
    timegym.tries._active_record()._add_run(other, source="comparison")
    comparison = report(noisy(30, 1), model="y").compare(base, metric="mae")
    assert comparison.tries == 1
    assert comparison.notes == ("1 earlier try on these cases recorded no 'mae' and is not counted.",)


def test_the_record_carries_over_to_a_new_session(tmp_path):
    path = tmp_path / "tries.jsonl"
    base = report(noisy(40, 0))
    with track_tries(path):
        report(noisy(40, 1), model="a").compare(base, metric="mae")
    assert timegym.tries._active_record() is None  # the end of the block stops the record
    track_tries(path)  # the next day, the same file
    assert report(noisy(40, 2), model="b").compare(base, metric="mae").tries == 2
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert lines[0]["event"] == "record"
    assert {line["event"] for line in lines} == {"record", "run", "comparison"}
    assert all("values" not in line for line in lines)


def test_a_file_that_is_not_a_record_is_refused(tmp_path):
    other = tmp_path / "notes.jsonl"
    other.write_text('{"hello": 1}\n')
    with pytest.raises(ValueError, match="is not a record of tries"):
        track_tries(other)
    path = tmp_path / "tries.jsonl"
    track_tries(path)
    with path.open("a") as handle:
        handle.write("not json\n")
    with pytest.raises(ValueError, match="line 2 of .* is not a line of a record of tries"):
        track_tries(path)


def test_track_tries_takes_a_file_name():
    with pytest.raises(TypeError, match="name of a file"):
        track_tries(3)
    with pytest.raises(TypeError, match="name of a file"):
        track_tries(None)


def test_hold_out_needs_a_record_and_one_date(tmp_path):
    with pytest.raises(ValueError, match="call timegym.track_tries"):
        hold_out(after="2020-04-01")
    record = track_tries(tmp_path / "tries.jsonl")
    hold_out(after="2020-04-01")
    hold_out(after="2020-04-01")  # the same date again: a notebook run from the top
    assert record.held_out == pd.Timestamp("2020-04-01")
    with pytest.raises(ValueError, match="already keeps the dates after 2020-04-01"):
        hold_out(after="2020-05-01")
    with pytest.raises(ValueError, match="neither"):
        hold_out(after="next spring")
    with pytest.raises(TypeError):
        hold_out(after=True)


def test_a_new_forecaster_after_the_final_test_warns(tmp_path, walk):
    record = track_tries(tmp_path / "tries.jsonl")
    hold_out(after="2020-04-15")  # day 105
    work = cases_from_series(walk[:"2020-04-15"], origins=range(60, 103, 3), horizon=3)
    final = cases_from_series(walk, origins=range(106, 150, 3), horizon=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", HeldOutReuseWarning)
        work_runs = [Pipeline(Average(days), name=f"{days} days").run(cases=work) for days in (3, 9)]
        assert "held_out" not in work_runs[0].metadata
        best = Pipeline(Average(9), name="9 days").run(cases=final)
        base = Pipeline(LastValueForecaster()).run(cases=final)
        assert best.metadata["held_out"] == {"after": "2020-04-15", "dates": 45, "reuse": False}
        final_test = best.compare(base, metric="mae")
        assert "this comparison is that test" in final_test.notes[0]
        Pipeline(Average(9), name="9 days").run(cases=final)  # the same results again: no warning
    with pytest.warns(HeldOutReuseWarning, match='"3 days" was scored on 45 dates after 2020-04-15') as caught:
        late = Pipeline(Average(3), name="3 days").run(cases=final)
    assert "so 3 forecasters have now been scored on those dates" in str(caught[0].message)
    assert '"9 days" and "LastValueForecaster"' in str(caught[0].message)
    assert caught[0].filename == __file__
    assert late.metadata["held_out"]["reuse"] is True
    again = late.compare(base, metric="mae")
    assert again.tries == 2
    assert again.notes == (
        'Held out: "3 days" was scored on dates after 2020-04-15 after the final test had used '
        "them, so this is not a clean final test.",
    )
    assert record.tries["held_out_dates"].tolist() == [0, 0, 45, 45, 45]


def test_the_session_that_scored_held_out_dates_ends_the_final_test(tmp_path, walk, monkeypatch):
    track_tries(tmp_path / "tries.jsonl")
    hold_out(after="2020-04-15")
    final = cases_from_series(walk, origins=range(106, 150, 3), horizon=3)
    Pipeline(Average(9), name="9 days").run(cases=final)
    Pipeline(Average(5), name="5 days").run(cases=final)  # same session, no comparison yet: part of the test
    monkeypatch.setattr(timegym.tries, "_SESSION", "a later session")
    with warnings.catch_warnings():
        warnings.simplefilter("error", HeldOutReuseWarning)
        Pipeline(Average(9), name="9 days").run(cases=final)  # a repeat is not a reuse
    with pytest.warns(HeldOutReuseWarning, match="3 forecasters have now been scored"):
        Pipeline(Average(3), name="3 days").run(cases=final)


def test_dates_that_arrive_later_start_clean(tmp_path, walk):
    track_tries(tmp_path / "tries.jsonl")
    hold_out(after="2020-04-15")
    first = cases_from_series(walk[:"2020-05-10"], origins=range(106, 128, 3), horizon=3)
    best = Pipeline(Average(9), name="9 days").run(cases=first)
    best.compare(Pipeline(LastValueForecaster()).run(cases=first), metric="mae")
    later = cases_from_series(walk, origins=range(131, 150, 3), horizon=3)  # after 10 May only
    with warnings.catch_warnings():
        warnings.simplefilter("error", HeldOutReuseWarning)
        fresh = Pipeline(Average(3), name="3 days").run(cases=later)
    assert fresh.metadata["held_out"]["reuse"] is False


def test_the_warning_can_stop_a_strict_study(tmp_path, walk):
    track_tries(tmp_path / "tries.jsonl")
    hold_out(after="2020-04-15")
    final = cases_from_series(walk, origins=range(106, 150, 3), horizon=3)
    base = Pipeline(LastValueForecaster()).run(cases=final)
    Pipeline(Average(9)).run(cases=final).compare(base, metric="mae")
    with warnings.catch_warnings():
        warnings.simplefilter("error", HeldOutReuseWarning)
        with pytest.raises(HeldOutReuseWarning):
            Pipeline(MeanForecaster()).run(cases=final)


def test_generated_series_are_never_held_out(tmp_path):
    record = track_tries(tmp_path / "tries.jsonl")
    hold_out(after=0)  # every step of a generated series comes after it
    run = Pipeline(LastValueForecaster()).run(["trend"], instances=2)
    assert "held_out" not in run.metadata
    assert record.tries["held_out_dates"].tolist() == [0]


def test_numbers_as_an_index(tmp_path):
    record = track_tries(tmp_path / "tries.jsonl")
    hold_out(after=100)
    series = pd.Series(np.random.default_rng(0).normal(size=140).cumsum(), name="y")
    run = Pipeline(Average(5)).run(cases=cases_from_series(series, origins=[90, 120], horizon=5))
    assert run.metadata["held_out"]["dates"] == 5  # rows 121 to 125
    assert record.held_out == 100.0


def test_forecasts_made_elsewhere_are_tries_and_replays_are_not(tmp_path, walk):
    record = track_tries(tmp_path / "tries.jsonl")
    cases = cases_from_series(walk, origins=range(60, 150, 10), horizon=2)
    ForecastRun.from_forecasts(cases, [[0.0, 0.0]] * len(cases), name="zero")
    run = Pipeline(LastValueForecaster()).run(["trend"], instances=1)
    run.report.replay_case(0)
    assert record.tries["forecaster"].tolist() == ["zero", "LastValueForecaster"]


def fenced(text, kind):
    """The ```python or ```text blocks of a page, in order."""
    return re.findall(rf"^```{kind}\n(.*?)^```", text, flags=re.M | re.S)


def test_guide_section_prints_what_the_page_shows(tmp_path, monkeypatch):
    import contextlib
    import io

    monkeypatch.chdir(tmp_path)  # the example writes its record here
    text = (Path(__file__).resolve().parents[1] / "docs/guides/compare-two-models.md").read_text(encoding="utf-8")
    start = text.index("## Count every model you try")
    setup = fenced(text[:text.index("## Side by side")], "python")  # imports and the two pipelines
    setup += fenced(text[text.index("## On your own data"):start], "python")  # the stores' cases
    section = text[start:]
    namespace = {"__name__": "guide"}
    with contextlib.redirect_stdout(io.StringIO()):
        for block in setup:
            exec(block, namespace)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for block in fenced(section, "python"):
            exec(block, namespace)
    shown = fenced(section, "text")
    (warning_shown,) = [block for block in shown if block.startswith("HeldOutReuseWarning")]
    assert printed.getvalue() == "".join(block for block in shown if block != warning_shown)
    (reuse,) = [w for w in caught if w.category is HeldOutReuseWarning]
    day = re.compile(r"used them on (\d+ \w+ \d{4})")
    page_day, run_day = day.search(warning_shown).group(1), day.search(str(reuse.message)).group(1)
    assert warning_shown.replace(page_day, run_day) == f"HeldOutReuseWarning: {reuse.message}\n"
    assert timegym.tries._active_record() is None  # the page ends by stopping the record
