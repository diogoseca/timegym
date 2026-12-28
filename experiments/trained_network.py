"""The trained network of protocol 3.1: a small neural network that is fitted until its optimizer stops by itself.

It takes the place of the window-standardized perceptron of Study 3, whose every fit stopped at an iteration limit.
Inputs, outputs, size and the row-wise standardization are the same (experiments/study3_learners.py); the hidden
units are tanh, the fit is by L-BFGS on all rows at once with an L2 penalty, and each target series has a network of
its own that sees the lags of every series. One network with several outputs would not do: in scikit-learn 1.9.1 the
squared loss is averaged over the outputs and its gradient is not, so L-BFGS, which needs both, stops early.

The training rows are rounded to single precision, as deep-learning libraries store them, before they reach the
optimizer. The rounding is what makes a fit repeatable to the last digit when a constant is added to the history: the
addition moves the standardized inputs by about 1e-15, and rounding removes the difference before training can
enlarge it.

Two ways of seeding the same network:

- ``network_matched_seed``: one training seed per case, used by every fit on that case, clean or faulty, shifted or not.
- ``network_free_seed``: every fit draws the next seed of the case's stream.

The module has the interface that experiments/study3_harness.py asks of a learner module: SeedStream and build().
"""
from __future__ import annotations

import numpy as np
from sklearn.neural_network import MLPRegressor

from . import study3_subject
from .study3_learners import PERIOD, WINDOW, SeedStream, WindowStandardizedMLP

LEARNERS = {"network_matched_seed": 4, "network_free_seed": 5}  # name: learner_index; 0 to 3 are protocol 3.0's
SETTINGS = {"hidden_layer_sizes": (32,), "activation": "tanh", "solver": "lbfgs", "alpha": 10.0,
            "max_iter": 20_000, "max_fun": 200_000, "tol": 1e-6}
NO_PENALTY = {**SETTINGS, "alpha": 1e-4}  # scikit-learn's default penalty


class MatchedSeed:
    """A stream that gives every fit the first seed of ``stream``."""

    def __init__(self, stream):
        self.seed = stream.draw()

    def draw(self) -> int:
        return self.seed


def _single_precision(values):
    return np.asarray(values, dtype=np.float32).astype(float)


class TrainedNetwork(WindowStandardizedMLP):
    """An MLPRegressor per series, on rows standardized by each series' window lags, fitted by L-BFGS until it stops."""

    def __init__(self, stream, n_targets, settings=None):
        super().__init__(stream, n_targets)
        self.settings = SETTINGS if settings is None else settings

    def fit(self, features, targets):
        center, scale, inputs = self._standardize(features)
        labels = _single_precision((np.asarray(targets, dtype=float) - center) / scale)
        inputs = _single_precision(inputs)
        seed = self.stream.draw()  # one seed a fit: the series' networks start from the same weights
        self.networks = [MLPRegressor(random_state=seed, **self.settings).fit(inputs, column) for column in labels.T]
        return self

    def predict(self, features):
        center, scale, inputs = self._standardize(features)
        return np.column_stack([network.predict(inputs) for network in self.networks]) * scale + center


def build(learner, stream=None, n_targets=2, subject=None, settings=None):
    """The forecaster of ``learner`` on ``subject`` (the clean pipeline by default, or a loaded faulty copy)."""
    if learner not in LEARNERS:
        raise ValueError(f"learner must be one of {tuple(LEARNERS)}")
    if stream is None:
        raise ValueError(f"{learner} needs a SeedStream")
    seeds = MatchedSeed(stream) if learner == "network_matched_seed" else stream
    subject = study3_subject if subject is None else subject
    return subject.SubjectForecaster(lambda: TrainedNetwork(seeds, n_targets, settings), window=WINDOW, period=PERIOD,
                                     scaling="none")
