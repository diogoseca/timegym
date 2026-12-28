"""Shared by the runners of protocol 3.1: the plan, the rule that it is committed first, and the record."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

from . import study3_common as common
from .common import sha256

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


def write_record(output: Path, results: dict, *, registered: dict, runtime: dict, extra: dict | None = None,
                 force: bool = False) -> dict:
    """results.json, manifest.json and runtime.json, as the runners of Study 3 write them."""
    return common.write_record(output, results, protocol_path=PROTOCOL, sources=tuple(plan_files()[1:]),
                               runtime=runtime, force=force,
                               extra={**registered, "study3_protocol_sha256": sha256(common.PROTOCOL), **(extra or {})})
