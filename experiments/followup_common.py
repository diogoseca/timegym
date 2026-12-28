"""Shared by the runners of protocol 3.1: the plan, the rule that it is committed first, and the record."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

from . import study3_common as common
from .common import protect_output, sha256

ROOT = common.ROOT
PROTOCOL = ROOT / "experiments/protocol-v3-followup.json"
RESULTS = ROOT / "experiments/results-v3-followup"
MODULES = ("followup_common", "trained_network", "error_split", "run_followup_network", "run_followup_errors")


def load_protocol(path: Path = PROTOCOL) -> dict:
    protocol = json.loads(Path(path).read_text(encoding="utf-8"))
    if protocol.get("protocol_version") != "3.1":
        raise ValueError("Not a protocol 3.1 file")
    return protocol


def plan_files() -> list[Path]:
    """The plan and the code it fixes; all of them must be committed and pushed before a run."""
    return [PROTOCOL] + [ROOT / f"experiments/{name}.py" for name in MODULES]


def _git(*arguments) -> str:
    found = subprocess.run(["git", "-C", str(ROOT), *arguments], capture_output=True, text=True)
    if found.returncode:
        raise RuntimeError(found.stderr.strip() or f"git {' '.join(arguments)} failed")
    return found.stdout.strip()


def registration() -> dict:
    """The commit that last changed the plan or its code; raises when it is not committed or not pushed."""
    names = [str(path.relative_to(ROOT)) for path in plan_files()]
    changed = _git("status", "--porcelain", "--", *names)
    if changed:
        raise RuntimeError(f"The plan or its code is not committed:\n{changed}")
    commit = _git("log", "-1", "--format=%H", "--", *names)
    if not _git("branch", "--remotes", "--contains", commit):
        raise RuntimeError(f"Commit {commit} of the plan is not on the remote yet; push it before the run")
    return {"plan_commit": commit, "plan_committed": _git("show", "-s", "--format=%cI", commit)}


def write_record(output: Path, results: dict, *, registered: dict, runtime: dict, force: bool = False) -> dict:
    """results.json, manifest.json and runtime.json, as the runners of Study 3 write them."""
    protect_output(Path(output), force=force)
    Path(output).mkdir(parents=True, exist_ok=True)
    (Path(output) / "results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    sources = {str(path.relative_to(ROOT)): sha256(path) for path in plan_files()}
    return write_manifest(output, {**registered, "source_files": sources}, runtime)


def write_manifest(output: Path, extra: dict, runtime: dict) -> dict:
    """manifest.json and runtime.json for the results.json in ``output``."""
    output = Path(output)
    manifest = {"results_sha256": sha256(output / "results.json"), "study3_protocol_sha256": sha256(common.PROTOCOL),
                **common.environment(), **extra}
    for name, content in (("manifest", manifest), ("runtime", runtime)):
        (output / f"{name}.json").write_text(json.dumps(content, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                             encoding="utf-8")
    return manifest
