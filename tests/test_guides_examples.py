"""Run the Python examples of each Guides page in order, as a reader pasting them would."""
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUIDES = sorted((ROOT / "docs" / "guides").glob("*.md"))
# Pages whose examples use libraries TimeGym does not install: the other-libraries job in CI installs them.
NEEDS = {"classic-methods": ("statsforecast", "statsmodels", "sktime")}


def python_blocks(page):
    return re.findall(r"^```python\n(.*?)^```", page.read_text(encoding="utf-8"), flags=re.M | re.S)


@pytest.mark.parametrize("page", GUIDES, ids=lambda page: page.stem)
def test_guide_examples_run(page, tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    for module in NEEDS.get(page.stem, ()):
        pytest.importorskip(module)
    monkeypatch.chdir(tmp_path)  # examples that save a file write it here
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    namespace = {"__name__": "guide"}
    try:
        for number, block in enumerate(python_blocks(page), start=1):
            exec(compile(block, f"{page.name} Python block {number}", "exec"), namespace)
        # A test file shown on a page defines its tests; run them too.
        for name, test in list(namespace.items()):
            if name.startswith("test_") and callable(test):
                test()
    finally:
        plt.close("all")
