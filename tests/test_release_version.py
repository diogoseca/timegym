"""Check the major.features.fixes counters and the release metadata they write."""
from datetime import date
import json
import re
import shutil

import pytest

pytest.importorskip('yaml')
from tools.release_version import (ROOT, apply, changelog_entry, github_release_notes, next_version,
                                   package_version, release_notes)
from tools.sync_citation import read_metadata


def pr(number, *names, title='Change'):
    return {'number': number, 'title': title, 'labels': [{'name': name} for name in names]}


def test_counters_add_merged_features_and_fixes_without_resetting():
    assert next_version('1.2.7', [pr(1, 'feature')]) == '1.3.7'
    assert next_version('1.3.7', [pr(2, 'fix')]) == '1.3.8'
    merged = [pr(3, 'feature'), pr(4, 'fix'), pr(5, 'feature', 'documentation'), pr(6, 'fix', 'feature')]
    assert next_version('1.3.8', merged) == '1.6.10'


def test_unlabelled_merges_do_not_release_and_major_restarts_counters():
    assert next_version('1.3.8', [pr(1), pr(2, 'documentation')]) is None
    assert next_version('1.3.8', []) is None
    assert next_version('1.3.8', [pr(1, 'feature')], major=True) == '2.0.0'
    with pytest.raises(ValueError, match='three integer counters'):
        next_version('1.3', [pr(1, 'fix')])


def test_release_notes_prefer_unreleased_text_and_otherwise_list_titles():
    changelog = '# Changelog\n\n## Unreleased\n\n- Hand-written note.\n\n## 1.1.0 — 2026-11-05\n\n- Old.\n'
    rest, notes = release_notes(changelog, [pr(9, 'fix', title='Ignored title')])
    assert notes == '- Hand-written note.'
    assert '## Unreleased' not in rest and '## 1.1.0 — 2026-11-05' in rest
    rest, notes = release_notes('# Changelog\n\n## 1.1.0 — 2026-11-05\n', [
        pr(7, 'feature', title='Add seasonal references'), pr(8, title='Fix a docs typo'),
        pr(9, 'fix', title='Keep index labels in evidence')])
    assert notes == '### Added\n\n- Add seasonal references (#7)\n\n### Fixed\n\n- Keep index labels in evidence (#9)'
    assert release_notes('# Changelog\n', [pr(5, 'fix', 'feature', title='Both')])[1] == '### Added\n\n- Both (#5)'
    assert release_notes('# Changelog\n', [])[1] == '### Changed\n\n- Start a new major version.'


def test_release_notes_keep_subheadings_and_drop_empty_ones():
    changelog = ('# Changelog\n\n## Unreleased\n\n### Added\n\n- New call.\n\n### Changed\n\n'
                 '### Fixed\n\n- Right answer.\n\n## 1.1.0 — 2026-11-05\n\n### Added\n\n- Old.\n')
    rest, notes = release_notes(changelog, [pr(9, 'fix', title='Ignored title')])
    assert notes == '### Added\n\n- New call.\n\n### Fixed\n\n- Right answer.'
    assert rest == '# Changelog\n\n## 1.1.0 — 2026-11-05\n\n### Added\n\n- Old.\n'
    # Subheadings with nothing under them are not notes: the pull request titles are.
    empty = '# Changelog\n\n## Unreleased\n\n### Added\n\n### Fixed\n\n## 1.1.0 — 2026-11-05\n'
    assert release_notes(empty, [pr(9, 'fix', title='Keep labels')])[1] == '### Fixed\n\n- Keep labels (#9)'


def test_changelog_entries_use_the_standard_subheadings():
    """Each entry sorts its notes under Added, Changed, Deprecated, Removed and Fixed, in that order."""
    order = ['Added', 'Changed', 'Deprecated', 'Removed', 'Fixed']
    entries = re.split(r'(?m)^## ', (ROOT / 'CHANGELOG.md').read_text())[1:]
    assert entries
    for entry in entries:
        heading, body = entry.split('\n', 1)
        if heading.startswith('1.0.0 ') or not body.strip():
            continue  # The unpublished first version is one paragraph; an empty Unreleased has no notes.
        assert body.lstrip('\n').startswith('### '), f'{heading}: notes before the first subheading'
        names = re.findall(r'(?m)^### (.*)$', body)
        assert names == sorted(set(names), key=order.index), f'{heading}: {names}'


def test_github_release_notes_are_the_changelog_entry_with_working_links():
    changelog = (ROOT / 'CHANGELOG.md').read_text()
    current = package_version()
    notes = github_release_notes(changelog, f'v{current}')
    assert notes.startswith(changelog_entry(changelog, current)[:200])
    assert f'pip install timegym=={current}' in notes and 'timegym.pdf' in notes
    assert f'https://github.com/diogoseca/timegym/blob/v{current}/CHANGELOG.md' in notes
    entry = ('# Changelog\n\n## 2.0.0 — 2027-01-02\n\n### Added\n\n- See [the scope](docs/concepts/scope.md), '
             '[the site](https://diogoseca.github.io/timegym/) and [below](#added).\n\n## 1.0.0 — 2026-10-30\n\nOld.\n')
    notes = github_release_notes(entry, 'v2.0.0')
    assert notes.startswith('### Added\n\n- See [the scope](https://github.com/diogoseca/timegym/blob/v2.0.0/'
                            'docs/concepts/scope.md), [the site](https://diogoseca.github.io/timegym/) and '
                            '[below](#added).\n\n---\n')
    assert 'Old.' not in notes
    with pytest.raises(ValueError, match='no entry for 3.0.0'):
        github_release_notes(entry, 'v3.0.0')


def test_apply_updates_notebook_citation_and_changelog_consistently(tmp_path):
    for name in ('source/12_package.ipynb', 'CITATION.cff', 'CHANGELOG.md'):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    # Pending notes under "## Unreleased" would replace the PR title checked below.
    unreleased = tmp_path / 'CHANGELOG.md'
    unreleased.write_text(release_notes(unreleased.read_text(), [])[0])
    ids =[cell['id'] for cell in json.loads((tmp_path / 'source/12_package.ipynb').read_text())['cells']]
    citation = tmp_path / 'CITATION.cff'
    citation.write_text(citation.read_text() + 'doi: 10.5281/zenodo.1234567\n')
    current = package_version(tmp_path)
    version = next_version(current, [pr(10, 'feature', title='Add a feature')])
    apply(tmp_path, version, date(2027, 1, 2), [pr(10, 'feature', title='Add a feature')])
    assert package_version(tmp_path) == version
    assert ids == [cell['id'] for cell in json.loads((tmp_path / 'source/12_package.ipynb').read_text())['cells']]
    changelog = (tmp_path / 'CHANGELOG.md').read_text()
    assert changelog.startswith(f'# Changelog\n\n## {version} — 2027-01-02\n\n### Added\n\n- Add a feature (#10)\n\n## {current} — ')
    assert 'doi: 10.5281/zenodo.1234567' not in citation.read_text()
    assert '\ndoi: 10.5281/zenodo.24139652\n' in citation.read_text()
    assert '    doi: "10.48550/arXiv.2105.01404"' in citation.read_text()
    (tmp_path / 'timegym').mkdir()
    (tmp_path / 'timegym/__init__.py').write_text(f'__version__ = "{version}"\n')
    metadata = read_metadata(tmp_path)
    assert (str(metadata['version']), str(metadata['date-released'])) == (version, '2027-01-02')


def test_apply_moves_subheaded_unreleased_notes_under_the_new_version(tmp_path):
    for name in ('source/12_package.ipynb', 'CITATION.cff', 'CHANGELOG.md'):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    changelog = tmp_path / 'CHANGELOG.md'
    released = release_notes(changelog.read_text(), [])[0].removeprefix('# Changelog\n').lstrip('\n')
    changelog.write_text('# Changelog\n\n## Unreleased\n\n### Added\n\n- A new call.\n\n'
                         '### Deprecated\n\n- An old name.\n\n' + released)
    current = package_version(tmp_path)
    version = next_version(current, [pr(11, 'fix')])
    apply(tmp_path, version, date(2027, 1, 2), [pr(11, 'fix', title='Ignored title')])
    text = changelog.read_text()
    assert text.startswith(f'# Changelog\n\n## {version} — 2027-01-02\n\n### Added\n\n- A new call.\n\n'
                           f'### Deprecated\n\n- An old name.\n\n## {current} — ')
    assert changelog_entry(text, version) == '### Added\n\n- A new call.\n\n### Deprecated\n\n- An old name.'
    (tmp_path / 'timegym').mkdir()
    (tmp_path / 'timegym/__init__.py').write_text(f'__version__ = "{version}"\n')
    metadata = read_metadata(tmp_path)
    assert (str(metadata['version']), str(metadata['date-released'])) == (version, '2027-01-02')
