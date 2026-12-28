"""Where a model's score loses its points: the arithmetic of protocol 3.1, part "errors".

A cell of the scorecard holds n series. On series i, U_i is the unavoidable error (the mean variance of the future
given the history) and A_i the avoidable error (the mean squared distance from the forecast to the answer key).
The score is 100 U / (U + A) with both averaged over the cell, as in the package, so the points lost are
100 A / (U + A).

- ``compare_with_right_model``: the same series are forecast by the row's own model family, fitted to the same
  history. Gives how many times larger the model's avoidable error is, with an interval over the shared series.
- ``split``: the same model is fitted on other series of the row with a much longer history. The points lost at
  the short history are divided into the part that is left at the long one (the cost of the wrong model: more data
  does not remove it) and the rest (estimation error). The two add up to the points lost.
- ``seed_parts``: the avoidable error of a network fitted several times on the same history, divided into the
  spread over training seeds and the error of the average forecast.

Intervals leave one series out in turn (jackknife) on the logarithm of a mean error, use Student's t with one
degree of freedom fewer than the series, and reach 1 + 1/sqrt(n) times as far on the side of the larger error,
the package's own rule for scores. An interval for a function of two independent means combines the two means'
intervals (Zou and Donner, 2008, doi 10.1002/sim.3095).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

LEVEL = 0.95


def _errors(values, name="errors"):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"The {name} must be a finite vector of at least two series, none negative")
    return values


def _cell(unavoidable, *avoidable):
    found = [_errors(unavoidable, "unavoidable errors")] + [_errors(item, "avoidable errors") for item in avoidable]
    if len({len(item) for item in found}) != 1:
        raise ValueError("The errors of one cell must have one value per series")
    return found


def _left_out(values):
    """The mean of ``values`` without each entry in turn."""
    return (values.sum() - values) / (len(values) - 1)


def _spread(values):
    """The jackknife standard error of leave-one-out values."""
    n = len(values)
    return float(np.sqrt((n - 1) / n * np.sum((values - values.mean()) ** 2)))


def _quantile(n, level):
    return float(stats.t.ppf(0.5 + level / 2, n - 1))


def mean_interval(values, level=LEVEL):
    """The mean of non-negative errors with its interval; (0, 0, 0) when every error is 0."""
    values = _errors(values)
    n, mean = len(values), float(values.mean())
    if mean == 0:
        return 0.0, 0.0, 0.0
    left_out = _left_out(values)
    if (left_out <= 0).any():  # one series carries the whole error: no spread can be measured
        return mean, 0.0, math.inf
    reach = _quantile(n, level) * _spread(np.log(left_out))
    return mean, mean * math.exp(-reach), mean * math.exp(reach * (1 + 1 / math.sqrt(n)))


def score_with_interval(unavoidable, avoidable, level=LEVEL):
    """The cell score with the interval that the package's scorecard prints for it."""
    from timegym.scorecard import _interval

    unavoidable, avoidable = _cell(unavoidable, avoidable)
    value = float(100 * unavoidable.mean() / (unavoidable.mean() + avoidable.mean()))
    low, high = _interval(list(zip(unavoidable, avoidable)), [True] * len(unavoidable), value, level)
    return {"score": value, "low": low, "high": high, "series": len(unavoidable)}


def compare_with_right_model(unavoidable, model, right, level=LEVEL):
    """How many times the right model's avoidable error the model makes, on the same series.

    ``verdict`` is "worse" or "better" when the interval of the ratio leaves out 1, else "level". ``points`` is the
    model's score minus the right model's on these series.
    """
    unavoidable, model, right = _cell(unavoidable, model, right)
    u, a, b = unavoidable.mean(), model.mean(), right.mean()
    out = {"points": float(100 * u / (u + a) - 100 * u / (u + b)), "series": len(model)}
    if np.array_equal(model, right):
        return {**out, "ratio": 1.0, "low": 1.0, "high": 1.0, "verdict": "level"}
    if min(_left_out(model).min(), _left_out(right).min()) <= 0:
        raise ValueError("A ratio needs avoidable errors above 0 in more than one series")
    reach = _quantile(len(model), level) * _spread(np.log(_left_out(model)) - np.log(_left_out(right)))
    ratio = float(a / b)
    low, high = ratio * math.exp(-reach), ratio * math.exp(reach)
    return {**out, "ratio": ratio, "low": low, "high": high,
            "verdict": "worse" if low > 1 else "better" if high < 1 else "level"}


def split(unavoidable, short, long, level=LEVEL):
    """Points lost at the short history, divided into the cost of the wrong model and estimation error.

    ``short`` and ``unavoidable`` belong to the cell's series; ``long`` holds the avoidable errors of the same
    model with the long history, on other series. With U and A the cell's mean errors and B the mean of ``long``,
    lost = 100 A / (U + A), wrong_model = 100 B / (U + A) and estimation = lost - wrong_model. ``estimation`` is
    negative when more history made the forecasts worse; ``wrong_model_share`` is B / A cut to the range 0 to 1.
    """
    unavoidable, short = _cell(unavoidable, short)
    u = float(unavoidable.mean())
    a, a_low, a_high = mean_interval(short, level)
    b, b_low, b_high = mean_interval(long, level)

    def wrong(a, b):
        return 100 * b / (u + a) if math.isfinite(a) else 0.0

    def estimation(a, b):
        return 100 * (a - b) / (u + a) if math.isfinite(a) else 100.0

    def combine(function, low_corners, high_corners):
        value = function(a, b)
        low = value - math.hypot(*(value - function(*corner) for corner in low_corners))
        high = value + math.hypot(*(function(*corner) - value for corner in high_corners))
        return {"points": value, "low": low, "high": high}

    whole = score_with_interval(unavoidable, short, level)
    return {"lost": {"points": 100 - whole["score"], "low": 100 - whole["high"], "high": 100 - whole["low"]},
            "wrong_model": combine(wrong, ((a_high, b), (a, b_low)), ((a_low, b), (a, b_high))),
            "estimation": combine(estimation, ((a_low, b), (a, b_high)), ((a_high, b), (a, b_low))),
            "wrong_model_share": min(1.0, b / a) if a > 0 else None,
            "series": len(short), "long_series": len(long)}


def seed_parts(forecasts, truth):
    """The avoidable error of one series over training seeds: each seed's error, their spread and the rest.

    ``forecasts`` has one row per training seed and ``truth`` is the answer key. ``seed_spread`` is the unbiased
    variance over seeds, averaged over the steps; ``average_forecast`` is what is left of the mean error, the
    avoidable error of the average forecast over endlessly many seeds.
    """
    forecasts, truth = np.asarray(forecasts, dtype=float), np.asarray(truth, dtype=float).ravel()
    forecasts = forecasts.reshape(len(forecasts), -1)
    if len(forecasts) < 2 or forecasts.shape[1] != len(truth):
        raise ValueError("Need at least two forecasts, each as long as the answer key")
    errors = np.mean((forecasts - truth) ** 2, axis=1)
    spread = float(np.mean(forecasts.var(axis=0, ddof=1)))
    return {"errors": errors.tolist(), "seed_spread": spread, "average_forecast": float(errors.mean() - spread)}
