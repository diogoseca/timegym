"""Keep every README link absolute and pointing at a page or file that exists.

The README is also the PyPI page, where a relative link leads nowhere. Its links
go to the docs site, to GitHub or to raw GitHub files instead; each one must still
name a page, file or heading that the repository has.
"""
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

import pytest

pytest.importorskip("markdown")

from markdown import markdown  # noqa: E402

from tools.docs_hooks import local_link_targets  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SITE = "https://diogoseca.github.io/timegym/"
GITHUB = "https://github.com/diogoseca/timegym/"
RAW = "https://raw.githubusercontent.com/diogoseca/timegym/main/"


def readme_links():
    return local_link_targets((ROOT / "README.md").read_text(encoding="utf-8"))


def site_source(path):
    """The repository file the docs site builds a page address from, or None."""
    path = unquote(path).strip("/")
    if not path:
        return ROOT / "README.md"
    for candidate in (f"{path}.md", f"{path}.ipynb", f"{path}/README.md"):
        if (ROOT / candidate).is_file():
            return ROOT / candidate
    return None


def heading_ids(page):
    html = markdown(page.read_text(encoding="utf-8"), extensions=["toc", "md_in_html", "tables", "fenced_code"])
    return set(re.findall(r'\bid="([^"]+)"', html))


def test_readme_links_are_absolute():
    relative = [link for link in readme_links() if not urlsplit(link).scheme]
    assert not relative, f"README.md has relative links, which lead nowhere on PyPI: {relative}"


def test_readme_links_reach_pages_files_and_headings_that_exist():
    missing = []
    for link in readme_links():
        parts = urlsplit(link)
        if link.startswith(SITE):
            page = site_source(parts.path[len(urlsplit(SITE).path):])
            if page is None:
                missing.append(link)
            elif parts.fragment and page.suffix == ".md" and parts.fragment not in heading_ids(page):
                missing.append(link)
        elif link.startswith(RAW):
            if not (ROOT / unquote(link[len(RAW):])).is_file():
                missing.append(link)
        elif link.startswith((GITHUB + "tree/main/", GITHUB + "blob/main/")):
            path = unquote(parts.path.split("/main/", 1)[1])
            if not (ROOT / path).exists():
                missing.append(link)
    assert not missing, f"README.md links to pages, files or headings that do not exist: {missing}"
