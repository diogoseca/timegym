"""The contributing guide's check list holds every command CI runs."""
from pathlib import Path
import re

import pytest

yaml = pytest.importorskip('yaml')
ROOT = Path(__file__).resolve().parents[1]
INSTALLS = re.compile(r'\bpip\b.*\binstall\b|apt-get')


def ci_commands():
    """The one-line commands of checks.yml, except the ones that install something."""
    workflow = yaml.safe_load((ROOT / '.github/workflows/checks.yml').read_text())
    commands = []
    for job in workflow['jobs'].values():
        for step in job['steps']:
            command = step.get('run', '').strip()
            if command and '\n' not in command and not INSTALLS.search(command):
                # The documentation job runs two test files that the full suite holds.
                commands.append('python -m pytest' if command.startswith('python -m pytest') else command)
    return commands


def test_the_check_list_runs_what_ci_runs():
    guide = (ROOT / 'docs/contributing.md').read_text()
    check_list = guide.split('\n## Before you open a pull request\n', 1)[1].split('\n## ', 1)[0]
    commands = ci_commands()
    assert 'python tools/export_notebooks.py --check' in commands and 'python -m pytest' in commands
    missing = [command for command in commands if command not in check_list]
    assert not missing, f'docs/contributing.md does not list these CI commands: {missing}'
