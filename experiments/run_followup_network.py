"""Run protocol 3.1, part "network": the planted bugs of Study 3 with a network that finishes training.

    python -m experiments.run_followup_network --workers 4
    python -m experiments.run_followup_network --workers 4 --resume

The bugs, the pipeline, the six conditions, the series, the checks and the decisions are those of Study 3, Part 2
(experiments/run_study3_mutants.py, used unchanged); only the learner is new (experiments/trained_network.py). Three
comparisons are made on the same faulty pipelines:

1. matched_seed: every fit on a case uses one training seed. All checks that apply to an exactly
   shift-equivariant learner run on the 93 evaluation cases of each condition.
2. different_seeds: the faulty pipeline is trained with other seeds than the clean one. Only the paired check with
   the clean pipeline depends on that; the two calibrated alarms are reported beside it.
3. calibrated_shift: the shift check for learners whose seed changes at every fit, on the first cases of each
   condition that the plan names, because it needs 41 fits a case.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from . import followup_common as followup, run_study3_mutants as study3, study3_common as common, study3_warnings
from .common import protect_output, sha256
from .trained_network import LEARNERS

PART = "network"


def learner_entry(name):
    return {"name": name, "index": LEARNERS[name]}


def bind(protocol, study3_protocol, output, workers, resume=False):
    """The configuration of Study 3, Part 2, with the learner module of this plan."""
    config = study3.bind(study3_protocol, output, workers)
    config.update(learner_module="experiments.trained_network", resume=resume,
                  calibrated_cases=int(protocol["part_network"]["calibrated_shift_cases_per_condition"]))
    return config


def select_sources(config, learner, fixed, ordered, clean):
    """The fixed sources and the first generic ones that run and are not equivalent, by the rule of Part 2."""
    def screen(sources):
        return {source["id"]: study3.classify(config, clean, units)
                for source, units in zip(sources, study3.run_screens(config, learner, sources, clean))}

    def usable(source):
        status = classes[source["id"]]["sizes"][study3.PRIMARY]
        return status["runnable"] and not status["equivalent"]

    wanted, classes, chosen, screened, position = config["generic_per_learner"], screen(fixed), [], [], 0
    batch = max(wanted, config["workers"])
    while len(chosen) < wanted and position < len(ordered):
        group = ordered[position:position + batch]
        position += len(group)
        classes.update(screen(group))
        screened += [source["id"] for source in group]
        chosen += [source for source in group if usable(source)][:wanted - len(chosen)]
    evaluated = [source for source in fixed if usable(source)] + chosen
    return classes, fixed + chosen, evaluated, screened


def run(config, fixed, ordered, matched=None, free=None):
    """The three comparisons, for the network with one seed a case (``matched``) and a new seed a fit (``free``)."""
    matched = matched or learner_entry("network_matched_seed")
    free = free or learner_entry("network_free_seed")
    classification = study3.classify_learners(config, [matched, free])
    shift_class = classification[matched["name"]]["class"]
    names = config["checks_by_class"][shift_class]
    checks = tuple(sorted({study3.CHECK_NAMES[name] for name in names} - {"output"} - {"calibrated_shift"}))
    clean = study3.run_clean(config, matched, checks)
    classes, sources, evaluated, screened = select_sources(config, matched, fixed, ordered, clean)
    out = {"shift_classification": classification, "generic_screened": screened,
           "evaluated": [source["id"] for source in evaluated],
           "matched_seed": study3.evaluate_learner(config, matched, sources, checks, clean=clean, classes=classes)}
    # The clean forecasts stay those of the matched arm, so each pair now differs in the training seed as well.
    out["different_seeds"] = study3.evaluate_learner(config, free, evaluated, ("scores",), clean=clean,
                                                     classes=classes)
    few = {**config, "scratch": config["scratch"] + "-calibrated-shift",
           "seeds": {**config["seeds"], "evaluation": [seeds[:config["calibrated_cases"]]
                                                       for seeds in config["seeds"]["evaluation"]]}}
    out["calibrated_shift"] = study3.evaluate_learner(few, free, evaluated, ("calibrated_shift",), classes=classes)
    return out


def write_tables(output, results):
    """The decisions as CSV files, and the warnings counted in the units that the run left in ``output``."""
    for arm in ("matched_seed", "different_seeds", "calibrated_shift"):
        for name, rows in study3.tables(results[arm]).items():
            if rows:
                study3._write_csv(output / f"{arm}-{name}.csv", rows)
    study3._write_csv(output / "shift_classification.csv",
                      [{"learner": name, **row} for name, row in results["shift_classification"].items()])
    warnings = [{"cases": label, **row} for label, folder in (("all", "units"), ("calibrated shift check",
                                                                               "units-calibrated-shift"))
                for row in study3_warnings.tally(output / folder)]
    study3._write_csv(output / "warnings.csv", warnings)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=followup.RESULTS / PART)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Keep the units that a stopped run finished")
    parser.add_argument("--force", action="store_true", help="Replace an existing record")
    args = parser.parse_args(argv)
    protocol, study3_protocol = followup.load_protocol(), common.load_protocol()
    registered = followup.registration()
    common.require_start(study3_protocol, "part-2")
    protect_output(args.output, force=args.force)
    from threadpoolctl import threadpool_limits

    from .study3_threads import require_one_thread, start_with_one_thread

    start_with_one_thread()
    started = time.perf_counter()
    mutants = study3.manifest_path(study3_protocol)
    subject = common.ROOT / study3_protocol["part_1_generated_mutants"]["subject"]["module"]
    _, sources = study3.manifest_sources(mutants, subject)
    generic = [source for source in sources if {label["kind"] for label in source["labels"]} == {"cosmic_ray"}]
    fixed = [source for source in sources if source not in generic]
    config = bind(protocol, study3_protocol, args.output, args.workers, args.resume)
    with threadpool_limits(limits=1):
        result = run(config, fixed, study3.generic_order(generic, config["generic_order"]))
        pools = require_one_thread()
    results = {"study_id": protocol["study_id"], "protocol_version": protocol["protocol_version"], "part": PART,
               "mutant_manifest_sha256": sha256(mutants), **study3._strip(result)}
    followup.write_record(args.output, results, registered=registered, force=args.force,
                          runtime={"seconds": time.perf_counter() - started, "workers": args.workers,
                                   "thread_limit": 1, "threadpools": pools, "resumed": args.resume})
    write_tables(args.output, results)
    print(json.dumps({"output": str(args.output), "seconds": round(time.perf_counter() - started)}))


if __name__ == "__main__":
    main()
