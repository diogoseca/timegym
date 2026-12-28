"""Run protocol 3.1, part "errors": each model's avoidable error, series by series, at three history lengths.

    python -m experiments.run_followup_errors --workers 4
    python -m experiments.run_followup_errors --workers 4 --models chronos_small

The models are the nine of Study 3, Part 6 (experiments/zoo/models.py), the quick start's Ridge pipeline, the row's
own fitted model family (``right_model``, and ``attainable_mark`` on the package's own series), and two more
networks: the trained network of this plan, and the same without a useful penalty. The perceptron of Study 3, which
stops at 500 iterations, is ``perceptron_500`` here because its training seeds are this plan's. Each model is fitted
and asked for a forecast directly on the series of the default scorecard grid; every forecast is checked against its
task before it is scored. One file per model goes to <output>/<model>.json, with a manifest beside it.

A unit of work is one model, one cell and one history length. Finished units stay in <output>/units, and a run that
is started again reads them back. The statsforecast models need the zoo environment and Chronos its own
(experiments/README.md); everything else also runs in the study lock.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import warnings

from . import followup_common as followup, study3_common as common
from .common import sha256
from .study3_threads import require_one_thread, start_with_one_thread

PART = "errors"
NETWORKS = ("perceptron_500", "trained_network", "network_no_penalty")
ZOO = ("last_value", "seasonal_naive", "ets", "auto_arima", "theta", "hgb_lags", "context_parroting")
PRETRAINED = ("chronos_small",)
RIGHT = ("right_model", "attainable_mark")
MODELS = RIGHT + ZOO + ("ridge_quick_start",) + NETWORKS + PRETRAINED


def cells(history_length, horizon=24):
    from timegym.grid import scenario_grid

    return scenario_grid(history_length=history_length, horizon=horizon)


def series_seeds(protocol, model, history_length):
    """The registered series seeds of one model at one history length."""
    part = protocol["part_errors"]
    first, count = part["own_series"].get(model) or part["series"][str(history_length)]
    count = part["fewer_series"].get(model, {}).get(str(history_length), count)
    return list(range(first, first + count))


def training_repeats(protocol, model, history_length):
    if model not in NETWORKS:
        return 1
    return int(protocol["part_errors"]["training_seeds"][model].get(str(history_length), 0))


def history_lengths(protocol, model):
    return [int(length) for length in protocol["part_errors"]["history_lengths"][model]]


def make_forecast(model, cell, task, protocol, position, repeat):
    """One fit and forecast; ``position`` is the series' place in its list, which with ``repeat`` sets the seed."""
    from . import study3_learners, trained_network

    if model in RIGHT:
        from timegym.scorecard import _fresh_from, _pattern_of

        return _fresh_from(_pattern_of(cell).attainable_by).fit(task.history).predict(task.future_index)
    if model == "ridge_quick_start":
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        from timegym import Pipeline

        return Pipeline([StandardScaler(), Ridge(alpha=1.0)], window_length=24).predict(task.history,
                                                                                          task.future_index)
    if model in NETWORKS:
        stream = study3_learners.SeedStream([protocol["seeds"]["network_training"], position, repeat])
        if model == "perceptron_500":
            forecaster = study3_learners.build("mlp_window_standardized", stream, n_targets=1)
        else:
            settings = trained_network.NO_PENALTY if model == "network_no_penalty" else None
            forecaster = trained_network.build("network_free_seed", stream, n_targets=1, settings=settings)
        return forecaster.fit(task.history).predict(task.future_index)
    from .zoo import models

    if model in PRETRAINED:
        import torch

        torch.manual_seed(protocol["seeds"]["chronos_sampling"] + position)
    return (models.build(model, common.load_protocol()).clone_unfitted().fit(task.history)
            .predict(task.future_index))


def point_of(output, task):
    """The point forecast of a valid forecast, one value per step; raises when an output check fails."""
    import numpy as np
    from timegym import Forecast

    if not isinstance(output, Forecast):
        output = Forecast(index=task.future_index.copy(), point=np.asarray(output, dtype=float).reshape(-1, 1),
                          target_names=tuple(task.history.columns))
    problems = output.validate(task)
    if problems:
        raise RuntimeError(f"The forecast fails the output checks: {problems}")
    return np.asarray(output.point, dtype=float).ravel()


def run_cell(model, position, history_length, seeds, repeats, protocol):
    """The errors of one model on one cell at one history length."""
    import numpy as np

    from .error_split import seed_parts

    cell = cells(history_length)[position]
    out = {"pattern": cell.pattern, "noise_sd": cell.noise_sd, "history_length": history_length, "seeds": seeds,
           "unavoidable": [], "avoidable": [], "stopped_at_limit": 0, "fits": 0}
    if repeats > 1:
        out.update(by_training_seed=[], seed_spread=[])
    for place, seed in enumerate(seeds):
        case = cell.scenario.generate(seed=seed)
        truth, points = np.asarray(case.reference.mean, dtype=float).ravel(), []
        for repeat in range(repeats):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                points.append(point_of(make_forecast(model, cell, case.task, protocol, place, repeat), case.task))
            out["fits"] += 1
            out["stopped_at_limit"] += any(item.category.__name__ == "ConvergenceWarning" for item in caught)
        errors = [float(np.mean((point - truth) ** 2)) for point in points]
        out["unavoidable"].append(float(np.mean(case.reference.variance)))
        out["avoidable"].append(errors[0])
        if repeats > 1:
            parts = seed_parts(points, truth)
            out["by_training_seed"].append(parts["errors"])
            out["seed_spread"].append(parts["seed_spread"])
    return out


def _unit(arguments):
    """One unit in a worker process: returns the stored record when an earlier run finished it."""
    path, digest, model, position, history_length, seeds, repeats, protocol = arguments
    path = Path(path)
    if path.is_file():
        stored = json.loads(path.read_text())
        if stored["digest"] == digest:
            return stored
    started = time.perf_counter()
    from threadpoolctl import threadpool_limits

    if model in PRETRAINED:
        import torch

        torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        record = run_cell(model, position, history_length, seeds, repeats, protocol)
        require_one_thread()
    stored = {"digest": digest, "record": record, "seconds": time.perf_counter() - started}
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(stored))
    partial.replace(path)
    return stored


def units_of(protocol, model, scratch, digest):
    return [(str(scratch / f"{model}-{length}-{position:02d}.json"), digest, model, position, length,
             series_seeds(protocol, model, length), training_repeats(protocol, model, length), protocol)
            for length in history_lengths(protocol, model) for position in range(len(cells(length)))]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=followup.RESULTS / PART)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS[:-1]))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--force", action="store_true", help="Replace the record of the chosen models")
    args = parser.parse_args(argv)
    protocol = followup.load_protocol()
    registered = followup.registration()
    existing = [path for model in args.models if (path := args.output / f"{model}.json").exists()]
    if existing and not args.force:
        raise FileExistsError("Records already exist: " + ", ".join(map(str, existing)))
    start_with_one_thread()
    scratch = args.output / "units"
    scratch.mkdir(parents=True, exist_ok=True)
    digest = registered["plan_commit"]
    with ProcessPoolExecutor(args.workers) as pool:
        for model in args.models:
            started = time.perf_counter()
            extra = {}
            if model in PRETRAINED:
                from .zoo import models, run_zoo

                revision = models.chronos_revision(common.load_protocol())
                extra["pretrained_environment"] = run_zoo.chronos_environment(revision)
            stored = list(pool.map(_unit, units_of(protocol, model, scratch, digest)))
            path = args.output / f"{model}.json"
            path.write_text(json.dumps({"model": model, "cells": [item["record"] for item in stored]},
                                       indent=1, sort_keys=True, allow_nan=False) + "\n")
            sources = {str(item.relative_to(common.ROOT)): sha256(item) for item in followup.plan_files()}
            manifest = {"model": model, "record_sha256": sha256(path), **registered, "source_files": sources,
                        **common.environment(("numpy", "scipy", "pandas", "scikit-learn", "threadpoolctl",
                                              "statsforecast", "torch", "chronos-forecasting", "timegym")), **extra}
            (args.output / f"{model}.manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n")
            (args.output / f"{model}.runtime.json").write_text(json.dumps(
                {"cpu_seconds": sum(item["seconds"] for item in stored), "workers": args.workers,
                 "seconds": time.perf_counter() - started, "thread_limit": 1}, indent=2) + "\n")
            print(f"{model}: {time.perf_counter() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
