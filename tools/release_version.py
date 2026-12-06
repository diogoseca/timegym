"""Compute and write the next release version from merged pull-request labels.

The version is ``major.features.fixes``: each merged pull request labelled
``feature`` adds one to the feature counter and each labelled ``fix`` adds one
to the fix counter. Neither counter resets the other. Only an explicit major
release starts the counters again at ``major+1.0.0``.

With ``--notes vX.Y.Z`` it prints the GitHub release notes for that version
instead: its CHANGELOG entry, with links that work on the release page.
"""
from __future__ import annotations

import argparse
from datetime import date
import json
import os
from pathlib import Path
import re
import subprocess

import yaml

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = 'diogoseca/timegym'
DOCS = 'https://diogoseca.github.io/timegym/'
FEATURE, FIX = 'feature', 'fix'
VERSION = re.compile(r'__version__ = "(\d+)\.(\d+)\.(\d+)"')
# A version's entry runs to the next "## " heading; its "### Added", "### Changed",
# "### Deprecated", "### Removed" and "### Fixed" subheadings stay inside it.
UNRELEASED = re.compile(r'^## Unreleased[^\n]*\n(.*?)(?=^## |\Z)', re.M | re.S)
EMPTY_SUBHEADING = re.compile(r'^### [^\n]*\n\s*(?=^### |\Z)', re.M)
RELATIVE_LINK = re.compile(r'(\]\()(?![a-z][a-z0-9+.-]*:|#)([^)\s]+)(\))', re.I)


def labels(pr: dict) -> set[str]:
    return {label if isinstance(label, str) else label['name'] for label in pr.get('labels', [])}


def next_version(current: str, prs: list[dict], *, major: bool = False) -> str | None:
    """Return the version after ``current``, or None when nothing is releasable."""
    match = re.fullmatch(r'(\d+)\.(\d+)\.(\d+)', current)
    if not match:
        raise ValueError(f'Version {current!r} must contain three integer counters')
    counters = list(map(int, match.groups()))
    if major:
        return f'{counters[0] + 1}.0.0'
    features = sum(FEATURE in labels(pr) for pr in prs)
    fixes = sum(FIX in labels(pr) for pr in prs)
    if not features and not fixes:
        return None
    return f'{counters[0]}.{counters[1] + features}.{counters[2] + fixes}'


def package_version(root: Path = ROOT) -> str:
    found = [VERSION.search(''.join(cell['source']))
             for cell in json.loads((root / 'source/12_package.ipynb').read_text())['cells']
             if cell['cell_type'] == 'code']
    found = [match for match in found if match]
    if len(found) != 1:
        raise ValueError('Expected one notebook-owned package version')
    return '.'.join(found[0].groups())


def release_notes(changelog: str, prs: list[dict]) -> tuple[str, str]:
    """Return the changelog without its Unreleased section, and the release notes.

    Hand-written notes under ``## Unreleased`` win, with their ``### Added``,
    ``### Changed``, ``### Deprecated`` or ``### Fixed`` subheadings; a
    subheading with nothing under it is dropped. Otherwise each labelled pull
    request contributes its title, under ``### Added`` for a feature and
    ``### Fixed`` for a fix.
    """
    match = UNRELEASED.search(changelog)
    written = EMPTY_SUBHEADING.sub('', match[1]).strip() if match else ''
    if match:
        changelog = changelog[:match.start()] + changelog[match.end():]
    if written:
        return changelog, written
    sections = {'Added': [pr for pr in prs if FEATURE in labels(pr)],
                'Fixed': [pr for pr in prs if FIX in labels(pr) and FEATURE not in labels(pr)]}
    notes = ['### ' + name + '\n\n' + '\n'.join(f"- {pr['title'].strip()} (#{pr['number']})" for pr in found)
             for name, found in sections.items() if found]
    return changelog, '\n\n'.join(notes) or '### Changed\n\n- Start a new major version.'


def changelog_entry(changelog: str, version: str) -> str:
    """Return the text of ``version``'s CHANGELOG entry, without its heading."""
    match = re.search(rf'^## {re.escape(version)} — [^\n]*\n(.*?)(?=^## |\Z)', changelog, re.M | re.S)
    if not match or not match[1].strip():
        raise ValueError(f'CHANGELOG.md has no entry for {version}')
    return match[1].strip()


def github_release_notes(changelog: str, tag: str, repository: str = REPOSITORY) -> str:
    """Return the GitHub release notes for ``tag``: its CHANGELOG entry and what the release holds.

    Relative links in the entry point to the files at the tag, since the release
    page cannot resolve them.
    """
    version = tag.removeprefix('v')
    files = f'https://github.com/{repository}/blob/{tag}/'
    entry = RELATIVE_LINK.sub(lambda link: f'{link[1]}{files}{link[2]}{link[3]}',
                              changelog_entry(changelog, version))
    return (f'{entry}\n\n---\n\n'
            f'Install this version with `pip install timegym=={version}`. The '
            f'[documentation]({DOCS}) shows how to use it, and the [changelog]({files}CHANGELOG.md) '
            'lists every version.\n\n'
            'Attached below: the package as published on PyPI (`.whl` and `.tar.gz`), and the paper '
            'about TimeGym as it stands at this version (`timegym.pdf`, with its LaTeX source '
            '`timegym.tex`).\n')


def apply(root: Path, version: str, released: date, prs: list[dict]) -> None:
    """Write the version into notebook 12, CITATION.cff and CHANGELOG.md."""
    notebook = root / 'source/12_package.ipynb'
    data = json.loads(notebook.read_text())
    for cell in data['cells']:
        text = ''.join(cell['source'])
        if cell['cell_type'] == 'code' and VERSION.search(text):
            text = VERSION.sub(f'__version__ = "{version}"', text)
            cell['source'] = text.splitlines(keepends=True)
    notebook.write_text(json.dumps(data, ensure_ascii=False, indent=1) + '\n')
    citation = root / 'CITATION.cff'
    text = re.sub(r'^version: .*$', f'version: {version}', citation.read_text(), flags=re.M)
    text = re.sub(r'^date-released: .*$', f'date-released: {released.isoformat()}', text, flags=re.M)
    # The concept DOI, also listed under identifiers, names every version and
    # stays. Any other root DOI is a previous version's and cannot identify this one.
    concept = {str(item.get('value')) for item in yaml.safe_load(text).get('identifiers') or []
               if item.get('type') == 'doi'}
    text = re.sub(r'^doi: (\S+)\n', lambda match: match.group(0) if match.group(1).strip('"\'') in concept else '',
                  text, flags=re.M)
    citation.write_text(text)
    changelog = root / 'CHANGELOG.md'
    text, notes = release_notes(changelog.read_text(), prs)
    if not text.startswith('# Changelog\n'):
        raise ValueError('CHANGELOG.md must start with "# Changelog"')
    rest = text[len('# Changelog\n'):].lstrip('\n')
    changelog.write_text(f'# Changelog\n\n## {version} — {released.isoformat()}\n\n{notes}\n\n{rest}')


def merged_prs(since: str, repository: str) -> list[dict]:
    """Pull requests merged into the checked-out branch after the ``since`` tag."""
    commits = subprocess.run(['git', 'log', '--first-parent', '--format=%H', f'{since}..HEAD'],
                             check=True, capture_output=True, text=True).stdout.split()
    prs = {}
    for sha in commits:
        found = json.loads(subprocess.run(
            ['gh', 'api', f'repos/{repository}/commits/{sha}/pulls'],
            check=True, capture_output=True, text=True).stdout)
        for pr in found:
            if pr.get('merged_at') and pr.get('merge_commit_sha') == sha:
                prs[pr['number']] = {'number': pr['number'], 'title': pr['title'],
                                     'labels': sorted(labels(pr))}
    return [prs[number] for number in sorted(prs)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--since', help='Tag of the previous release')
    parser.add_argument('--notes', metavar='TAG',
                        help='Print the GitHub release notes for TAG from CHANGELOG.md, and nothing else')
    parser.add_argument('--prs', type=Path, help='JSON list of pull requests instead of asking GitHub')
    parser.add_argument('--major', action='store_true', help='Start the next major version')
    parser.add_argument('--date', type=date.fromisoformat, default=date.today())
    parser.add_argument('--apply', action='store_true', help='Write the new version into the tree')
    parser.add_argument('--github-output', type=Path)
    args = parser.parse_args()
    if args.notes:
        print(github_release_notes((ROOT / 'CHANGELOG.md').read_text(), args.notes), end='')
        return 0
    if not args.since:
        parser.error('--since is required unless --notes is given')
    current = package_version()
    if 'v' + current != args.since:
        parser.exit(2, f'Package version {current} is not the released {args.since}\n')
    prs = (json.loads(args.prs.read_text()) if args.prs
           else merged_prs(args.since, os.environ['GITHUB_REPOSITORY']))
    version = next_version(current, prs, major=args.major)
    if version and args.apply:
        apply(ROOT, version, args.date, prs)
    print(json.dumps({'current': current, 'version': version, 'pull_requests': prs}, indent=1))
    if args.github_output:
        with args.github_output.open('a') as output:
            output.write(f"version={version or ''}\nrelease={str(bool(version)).lower()}\n")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
