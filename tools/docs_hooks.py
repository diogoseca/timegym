"""Stage linked repository documents so local and built-site links both work.

MkDocs invokes this hook; it never executes notebook code or changes the repo.
Only documentation and its transitive local file links enter the temporary tree.
Rendered notebooks keep their repository-relative links, so the hook also
points those links at the built pages, or at GitHub for files the site does not
render. Pages that moved keep their old URLs as small redirect pages.

The hook also finishes each page for people and for programs that read it:
- every page gets a title that matches its heading and a description taken from
  its first paragraph, which the theme override turns into meta and link-preview
  tags;
- notebook pages link their stylesheets instead of repeating them, serve plots as
  PNG files with alt text, offer Download and Open in Colab links, and keep
  prompts and copy-button text out of the search index;
- pictures below the first one load when scrolled to, and the notebook plugin's
  MathJax loader stays only on pages with maths;
- research and maintainer pages (UNLISTED) stay readable but are kept out of
  search engines, the sitemap and the site search;
- after the build, every page gets a Markdown copy next to it (index.html.md),
  and llms.txt and llms-full.txt list and hold them.
"""
from __future__ import annotations

import atexit
import base64
import hashlib
import html as html_text
from pathlib import Path, PurePosixPath
from html.parser import HTMLParser
import json
import posixpath
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import quote, unquote, urljoin, urlsplit

from markdown import markdown
from mkdocs.exceptions import PluginError
from mkdocs.plugins import event_priority
from mkdocs.utils import get_relative_url


_STAGING = []


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []

    def handle_starttag(self, tag, attrs):
        attribute = {"a": "href", "img": "src"}.get(tag)
        if attribute:
            target = dict(attrs).get(attribute)
            if target:
                self.targets.append(target)


def local_link_targets(source: str) -> list[str]:
    # Markdown escapes fenced/inline code and separates optional link titles.
    # md_in_html reads the Markdown inside blocks such as the example gallery's card grid.
    parser = _Links()
    parser.feed(markdown(source, extensions=["fenced_code", "md_in_html"]))
    return parser.targets


def on_config(config):
    root = Path(config.config_file_path).resolve().parent
    temporary = TemporaryDirectory(prefix="timegym-docs-")
    _STAGING.append(temporary)
    atexit.register(temporary.cleanup)
    stage = Path(temporary.name)
    pending = [root / "README.md", *[path for path in [root / "CHANGELOG.md"] if path.exists()],
               *sorted((root / "docs").rglob("*.md")), *sorted((root / "docs").rglob("*.css")),
               *sorted((root / "tutorials").glob("[0-9][0-9]_*.ipynb")),
               *sorted((root / "examples").glob("*.ipynb"))]
    copied = set()
    while pending:
        source = pending.pop()
        resolved = source.resolve()
        if not resolved.is_relative_to(root) or source.is_symlink():
            raise PluginError(f"Documentation link leaves the source tree: {source}")
        if not source.is_file():
            raise PluginError(f"Missing linked documentation file: {source}")
        if resolved in copied:
            continue
        copied.add(resolved)
        destination = stage / resolved.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(resolved, destination)
        if source.suffix == ".md":
            for target in local_link_targets(source.read_text(encoding="utf-8")):
                if raw_prefix(config) and target.startswith(raw_prefix(config)):
                    # README images use raw GitHub URLs so PyPI can show them;
                    # the site serves its own copy, which must exist.
                    pending.append(root / unquote(target[len(raw_prefix(config)):]))
                    continue
                parts = urlsplit(target)
                if parts.scheme or parts.netloc or not parts.path:
                    continue
                pending.append(source.parent / unquote(parts.path))
    config["docs_dir"] = str(stage)
    # The header and llms.txt name the version these pages document; the Colab
    # links open the notebooks of the commit being built.
    extra = config.get("extra")
    if extra is not None:
        extra["timegym_version"] = package_version(root)
        extra["source_commit"] = source_commit(root)
    # `serve` otherwise watches only the temporary copies. Watch original
    # directories as well, so edits and new linked files trigger fresh staging.
    watch = list(config.get("watch", []))
    for path in (root / "README.md", root / "docs", root / "tutorials", root / "source",
                 root / "examples", root / "experiments", root / "paper",
                 root / "tools", root / "CHANGELOG.md", root / "CITATION.cff"):
        if path.exists() and str(path) not in watch:
            watch.append(str(path))
    config["watch"] = watch
    return config


def raw_prefix(config):
    """The raw.githubusercontent.com address of the main branch, from repo_url."""
    repo = (config.get("repo_url") or "").rstrip("/")
    if not repo.startswith("https://github.com/"):
        return ""
    return repo.replace("https://github.com/", "https://raw.githubusercontent.com/", 1) + "/main/"


def on_page_markdown(markdown, page, config, files):
    """Serve README images from the site rather than from GitHub."""
    prefix = raw_prefix(config)
    if not prefix or prefix not in markdown:
        return markdown
    here = posixpath.dirname(page.file.src_uri)
    return re.sub(
        re.escape(prefix) + r"([^)\s\"']+)",
        lambda match: posixpath.relpath(match.group(1), here or "."),
        markdown,
    )


_HREF = re.compile(r'(<a\b[^>]*?\bhref=")([^"]*)(")')


def notebook_link(href, page_src, page_url, files, repo_url):
    """Return the built-site form of a link written relative to a notebook.

    A link to a rendered page becomes a relative page URL; a link to any other
    repository file becomes a GitHub URL. External, absolute and in-page links
    are returned unchanged.
    """
    parts = urlsplit(href)
    if parts.scheme or parts.netloc or not parts.path or parts.path.startswith("/"):
        return href
    target = posixpath.normpath(str(PurePosixPath(page_src).parent / unquote(parts.path)))
    if target == ".." or target.startswith("../"):
        return href
    fragment = f"#{parts.fragment}" if parts.fragment else ""
    linked = files.get_file_from_path(target)
    if linked is not None and linked.is_documentation_page():
        return get_relative_url(linked.url, page_url) + fragment
    if not repo_url:
        return href
    return f"{repo_url.rstrip('/')}/blob/main/{quote(target)}{fragment}"


def on_page_content(html, page, config, files):
    if page.file.src_uri.endswith(".ipynb"):
        repo_url = config.get("repo_url")
        html = _HREF.sub(
            lambda match: match.group(1)
            + notebook_link(match.group(2), page.file.src_uri, page.url, files, repo_url)
            + match.group(3),
            html,
        )
        html = finish_notebook(html, page, config)
    html = lazy_images(html)
    if has_maths(html):
        _BUILD.maths.add(page.url)
    finish_page(html, page, config)
    return html


# Tutorials lived in notebooks/ with other numbers until the tutorials and the
# source notebooks were split; old links (the 1.1.0 PyPI page among them) keep working.
MOVED_PAGES = {
    "notebooks/00_quick_start/": "tutorials/01_quick_start/",
    "notebooks/28_custom_model/": "tutorials/02_custom_model/",
    "notebooks/23_faults_repairs_and_replay/": "tutorials/03_faults_repairs_and_replay/",
    "notebooks/29_target_transforms/": "tutorials/04_target_transforms/",
    "notebooks/30_reductions/": "tutorials/05_reductions/",
    "notebooks/21_multivariate_forecasting/": "tutorials/06_multivariate_forecasting/",
    "notebooks/24_real_data_forecasts/": "tutorials/07_real_data_forecasts/",
    "notebooks/20_univariate_uncertainty/": "tutorials/08_univariate_uncertainty/",
    "notebooks/22_multivariate_uncertainty/": "tutorials/09_multivariate_uncertainty/",
    "notebooks/25_capability_sweeps/": "tutorials/10_capability_sweeps/",
    "notebooks/26_composed_and_financial_stresses/": "tutorials/11_composed_and_financial_stresses/",
    "notebooks/27_joint_financial_uncertainty/": "tutorials/12_joint_financial_uncertainty/",
    "docs/notebooks/": "docs/tutorials/",
    "docs/api/market-data/": "docs/reference/",
    # The folder guides of tutorials/ and examples/ left the site for its own pages.
    "tutorials/": "docs/tutorials/",
    "examples/": "docs/examples/",
}

_REDIRECT = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Moved</title>
<meta name="robots" content="noindex">
<link rel="canonical" href="{absolute}">
<meta http-equiv="refresh" content="0; url={relative}">
</head>
<body><p>This page moved to <a href="{relative}">{relative}</a>.</p></body>
</html>
"""


def on_post_build(config):
    site = Path(config["site_dir"])
    base = (config.get("site_url") or "").rstrip("/") + "/"
    write_build_files(site, base, config)
    for old, new in MOVED_PAGES.items():
        if not (site / new / "index.html").is_file():
            raise PluginError(f"Redirect target is not a built page: {new}")
        page = site / old / "index.html"
        if page.exists():
            raise PluginError(f"Redirect would overwrite a built page: {old}")
        page.parent.mkdir(parents=True, exist_ok=True)
        relative = posixpath.relpath(new, old) + "/"
        page.write_text(_REDIRECT.format(absolute=base + new, relative=relative), encoding="utf-8")


# ---------------------------------------------------------------------------
# What the build collects page by page, written out in on_post_build.


class _Build:
    def __init__(self):
        self.nav = None
        self.stylesheets = {}  # site path -> CSS text shared by notebook pages
        self.figures = {}  # site path -> PNG bytes of a notebook plot
        self.pages = {}  # page URL -> (page, title, description, Markdown copy)
        self.maths = set()  # URLs of pages whose text holds maths


_BUILD = _Build()


def on_pre_build(config):
    global _BUILD
    _BUILD = _Build()


def on_nav(nav, config, files):
    _BUILD.nav = nav
    return nav


def source_commit(root):
    """The commit being built, or None outside a git checkout."""
    try:
        result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def package_version(root):
    """The version in timegym/__init__.py, without importing the package."""
    init = Path(root) / "timegym" / "__init__.py"
    if not init.is_file():
        return None
    match = re.search(r'^__version__ = "([^"]+)"$', init.read_text(encoding="utf-8"), re.M)
    return match.group(1) if match else None


# Research and maintainer pages: readable at their addresses and linked where they
# are needed, but kept out of search engines, the sitemap, the site search and llms.txt.
UNLISTED = ("paper/", "experiments/", "tools/", "source/", "docs/images/")

# Descriptions for pages whose first paragraph does not summarise them.
DESCRIPTIONS = {
    "CHANGELOG.md": "What changed in each TimeGym release, newest first.",
    "docs/release.md": (
        "How TimeGym versions are numbered and released, which Python versions it "
        "supports, and which version the documentation site describes."
    ),
}

# Top-level nav sections that llms.txt lists under "Optional": pages for people
# who change TimeGym rather than use it.
LLMS_OPTIONAL = ("Develop",)

# llms-full.txt holds every Markdown page outside the Examples and "Optional",
# plus these notebooks, and must stay small enough to read in one go (about 4
# characters a token: 400,000 characters is about 100,000 tokens). The custom
# model tutorial is left out: the "Your own model" guide holds its steps in Markdown.
LLMS_FULL_NOTEBOOKS = ("tutorials/01_quick_start.ipynb",)
# Pages to look things up in rather than read through; llms.txt still lists them.
# The tutorials page and the capability map are tables of notebooks that llms-full.txt leaves out anyway.
LLMS_FULL_LEAVE_OUT = ("docs/scenario-equations.md", "docs/guides/upgrading.md", "docs/tutorials.md",
                       "docs/guides/cite.md", "docs/concepts/capability-map.md")
LLMS_FULL_LIMIT = 400_000
# The classic methods guide maps a textbook's chapters to TimeGym: a page to look things up in.
# How to pass a StatsForecast model is in "Your own model" and "Models and reductions".
LLMS_FULL_LEAVE_OUT += ("docs/guides/classic-methods.md",)
# The page on composed and joint processes is a reference for four further kinds of series, read when one is
# used; the scenarios page and "Extend TimeGym" cover the kinds every run draws.
LLMS_FULL_LEAVE_OUT += ("docs/api/processes.md",)
# The API reference is a table of names pointing to the API pages, which llms-full.txt holds in full.
LLMS_FULL_LEAVE_OUT += ("docs/reference.md",)
# The fault fixtures are a table of eight test faults, looked up by name when one is used.
LLMS_FULL_LEAVE_OUT += ("docs/api/fault-fixtures.md",)
# The data preparation page documents differencing, the reversible target transforms and readings taken at
# irregular times, looked up when one is used; the API overview still names each of them.
LLMS_FULL_LEAVE_OUT += ("docs/api/data-preparation.md",)
# The synthetic scenarios page explains the kinds of series one by one; the scorecard page's table says what can
# and cannot be predicted on each, and the scenarios page lists their parameters.
LLMS_FULL_LEAVE_OUT += ("docs/stress-cases.md",)


# ---------------------------------------------------------------------------
# Notebook pages


_STYLE = re.compile(r"<style\b[^>]*>(.*?)</style>", re.S)
_DATA_IMAGE = re.compile(
    r'<img\b([^>]*?)\s*\bsrc="data:image/(png|jpeg);base64,([A-Za-z0-9+/=\s]+)"([^>]*)>'
)
_CELL_ID = re.compile(r'\bid="cell-id=([^"]+)"')
_SEARCH_NOISE = re.compile(
    r'<(div|a)\b(?=[^>]*\bclass="(?:jp-InputPrompt|jp-OutputPrompt|zeroclipboard-container'
    r'|clipboard-copy-txt|anchor-link)\b)'
)
_MATHJAX = re.compile(r"<script data-mkdocs-jupyter-mathjax=.*?</script>\s*", re.S)
_MATHS = re.compile(
    r"\$\$|\\\(|\\\[|\\begin\{|(?<![\w$\\])\$(?=[^\s$])[^$\n]*?[^\s$\\]\$(?![\w$])"
)


def finish_notebook(html, page, config):
    """Make a rendered notebook light, accessible and runnable elsewhere."""
    # The Jupyter stylesheets (about 590 KB) are the same on every notebook page:
    # link one shared copy, which the browser caches, from the page head.
    links = []

    def share(match):
        css = match.group(1)
        if len(css) < 2048:
            return match.group(0)
        path = f"assets/notebooks/{hashlib.sha256(css.encode('utf-8')).hexdigest()[:16]}.css"
        _BUILD.stylesheets[path] = css
        links.append(get_relative_url(path, page.url))
        return ""

    html = _STYLE.sub(share, html)
    page.meta["stylesheets"] = links

    # Plots become PNG files next to the page, named after their cell, with alt text.
    alts = figure_alts(page)
    cells = [(match.start(), match.group(1)) for match in _CELL_ID.finditer(html)]
    used, seen = set(), {}

    def figure(match):
        cell = next((name for start, name in reversed(cells) if start < match.start()), "figure")
        stem = re.sub(r"[^A-Za-z0-9_-]+", "-", cell).strip("-") or "figure"
        name, number = f"{stem}.{_EXTENSIONS[match.group(2)]}", 1
        while name in used:
            number += 1
            name = f"{stem}-{number}.{_EXTENSIONS[match.group(2)]}"
        used.add(name)
        data = base64.b64decode(re.sub(r"\s+", "", match.group(3)))
        _BUILD.figures[posixpath.join(page.url, name)] = data
        options = alts.get(cell) or [f"Figure from {page.title}"]
        seen[cell] = seen.get(cell, -1) + 1
        alt = options[min(seen[cell], len(options) - 1)]
        attributes = re.sub(r'\s*\balt="[^"]*"', "", match.group(1) + match.group(4)).strip()
        size = png_size(data) if match.group(2) == "png" else None
        dimensions = f' width="{size[0]}" height="{size[1]}"' if size else ""
        return (f'<img alt="{html_text.escape(alt)}" src="{quote(name)}"{dimensions}'
                f'{" " + attributes if attributes else ""}>')

    html = _DATA_IMAGE.sub(figure, html)

    # Prompts, permalink signs and the copy button's hidden copy of each cell stay
    # out of the search index (the search plugin drops the attribute afterwards).
    html = _SEARCH_NOISE.sub(r'<\1 data-search-exclude="true"', html)

    # Code boxes scroll sideways; make them reachable from the keyboard.
    html = html.replace('<div class="highlight-ipynb', '<div tabindex="0" class="highlight-ipynb')

    # Under the title: the notebook itself, and a running copy in Colab.
    html = re.sub(r"</h1>", lambda match: "</h1>" + notebook_links(page, config), html, count=1)

    return html


def has_maths(html):
    """Whether a page's text, outside code, holds TeX maths for MathJax to typeset."""
    text = re.sub(r"<(pre|code|script|style)\b.*?</\1>", "", html, flags=re.S)
    text = re.sub(r'<div\b[^>]*\bclass="clipboard-copy-txt".*?</div>', "", text, flags=re.S)
    return bool(_MATHS.search(re.sub(r"<[^>]+>", " ", text)))


_EXTENSIONS = {"png": "png", "jpeg": "jpg"}


def png_size(data):
    """Width and height from a PNG header, or None."""
    if data[:8] != b"\x89PNG\r\n\x1a\n" or len(data) < 24:
        return None
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


def notebook_links(page, config):
    name = posixpath.basename(page.file.src_uri)
    links = [f'<a href="{quote(name)}" download>Download the notebook</a>']
    repo = (config.get("repo_url") or "").rstrip("/")
    if repo.startswith("https://github.com/"):
        extra = config.get("extra") or {}
        version = extra.get("timegym_version")
        ref = extra.get("source_commit") or (f"v{version}" if version else "main")
        colab = repo.replace("https://github.com/", "https://colab.research.google.com/github/", 1)
        # Colab does not have TimeGym installed.
        links.append(f'<a href="{colab}/blob/{ref}/{quote(page.file.src_uri)}">Open in Colab</a>'
                     ' (run <code>%pip install timegym</code> first)')
    return f'<p class="notebook-links" data-search-exclude="true">{" · ".join(links)}</p>'


_SCORECARD = re.compile(
    r"Scorecard\('(?P<name>.*?)', score=(?P<score>\d+)/100, (?P<patterns>\d+) patterns? x "
    r"(?P<levels>\d+) noise levels?"
)


def figure_alts(page):
    """Alt text for each plot of a notebook, by cell id, in output order.

    A scorecard is described by what it shows; any other plot by the sentence that
    introduces it, the last sentence of the Markdown cell before its code.
    """
    try:
        notebook = json.loads(Path(page.file.abs_src_path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    alts, introduction = {}, None
    for cell in notebook.get("cells", []):
        source = "".join(cell.get("source", []))
        if cell.get("cell_type") == "markdown":
            introduction = introducing_sentence(source) or introduction
            continue
        found = []
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            if not any(kind in data for kind in ("image/png", "image/jpeg")):
                continue
            plain = "".join(data.get("text/plain", ""))
            card = _SCORECARD.search(plain)
            if card:
                found.append(
                    f"Scorecard of {card['name']}: {card['score']} out of 100. "
                    f"One row per kind of series ({card['patterns']}) and one column "
                    f"per noise level ({card['levels']}), each with an example forecast "
                    "and its score, then the mistakes it makes."
                )
            else:
                found.append(introduction or f"Figure from {page.title}")
        if found and cell.get("id"):
            alts[cell["id"]] = found
    return alts


def introducing_sentence(source):
    """The last sentence of the last paragraph of a Markdown cell, as plain text."""
    source = re.sub(r"```.*?```", "", source, flags=re.S)
    paragraphs = [
        part.strip() for part in re.split(r"\n\s*\n", source)
        if part.strip() and not part.lstrip().startswith(("#", "-", "*", "|", ">", "1."))
    ]
    if not paragraphs:
        return None
    text = paragraphs[-1]
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\*\*?|`", "", text)
    text = re.sub(r"(?<!\w)_(\S(?:.*?\S)?)_(?!\w)", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])", text)
    chosen = sentences[-1]
    if len(chosen) < 60 and len(sentences) > 1:
        chosen = f"{sentences[-2]} {chosen}"
    chosen = chosen.rstrip(":").strip()
    if len(chosen) > 300:
        chosen = chosen[:300].rsplit(" ", 1)[0] + "…"
    elif chosen and chosen[-1] not in ".!?":
        chosen += "."
    return chosen or None


@event_priority(-100)
def on_post_page(output, page, config):
    """Keep the notebook plugin's MathJax loader only on pages with maths."""
    if page.url in _BUILD.maths:
        return output
    return _MATHJAX.sub("", output)


# ---------------------------------------------------------------------------
# Every page: title, description, search and sitemap, lazy images, Markdown copy


_IMG = re.compile(r"<img\b[^>]*>")


def lazy_images(html):
    """Load the page's pictures as they scroll into view, except the first one.

    The first picture is often the first thing on screen (the scorecard on the
    home page); remote badges are left as they are.
    """
    first = True

    def lazy(match):
        nonlocal first
        tag = match.group(0)
        source = re.search(r'\bsrc="([^"]*)"', tag)
        if not source or urlsplit(source.group(1)).scheme or "loading=" in tag:
            return tag
        if first:
            first = False
            return tag
        return tag[:4] + ' loading="lazy"' + tag[4:]

    return _IMG.sub(lazy, html)


def finish_page(html, page, config):
    """Set the page's title, description and indexing, and keep its Markdown copy."""
    src = page.file.src_uri
    if src.startswith(UNLISTED):
        page.meta["robots"] = "noindex"
        page.meta["search"] = {"exclude": True}
    tree = parse_html(html)
    heading = next(tree.find("h1"), None)
    title = plain_text(heading) if heading is not None else page.title
    if title and title != page.title and "title" not in page.meta:
        page.meta["title"] = html_text.escape(title, quote=False)
    if page.is_homepage:
        description = config.get("site_description")
    else:
        description = page.meta.get("description") or DESCRIPTIONS.get(src) or summary(tree)
    if description:
        page.meta["description"] = html_text.escape(description)
    copy = MarkdownCopy(site_url(config) + page.url).render(tree)
    if heading is None:
        copy = f"# {page.title}\n\n{copy}"
    _BUILD.pages[page.url] = (page, title or page.title, description, copy)


def site_url(config):
    return (config.get("site_url") or "").rstrip("/") + "/"


def summary(tree, limit=160):
    """The page's first real paragraph, cut to about a search snippet's length."""
    started = False
    for element in tree.iter():
        if element.tag == "h1":
            started = True
        if not started or element.tag != "p" or element.inside(_NOT_SUMMARY):
            continue
        text = re.sub(r"^In short\.\s*", "", plain_text(element))
        if len(text) < 40 or text.endswith(":"):
            continue
        if len(text) <= limit:
            return text
        cut = text[:limit]
        end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
        if end >= 70:
            return cut[:end + 1]
        return cut.rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return None


_NOT_SUMMARY = {"table", "li", "blockquote", "details", "admonition", "notebook-links",
                "doc-signature", "jp-OutputArea"}


# ---------------------------------------------------------------------------
# A small HTML tree and its Markdown rendering, for the pages' Markdown copies


_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
         "param", "source", "track", "wbr"}


class _Element:
    __slots__ = ("tag", "attrs", "children", "parent")

    def __init__(self, tag, attrs=None, parent=None):
        self.tag, self.attrs, self.children, self.parent = tag, attrs or {}, [], parent

    @property
    def classes(self):
        return set((self.attrs.get("class") or "").split())

    def iter(self):
        yield self
        for child in self.children:
            if isinstance(child, _Element):
                yield from child.iter()

    def find(self, tag):
        return (element for element in self.iter() if element.tag == tag)

    def inside(self, names):
        """Whether this element or an ancestor has one of these tags or classes."""
        element = self
        while element is not None:
            if element.tag in names or element.classes & names:
                return True
            element = element.parent
        return False


class _TreeBuilder(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = self.current = _Element("root")

    def handle_starttag(self, tag, attrs):
        element = _Element(tag, {name: value or "" for name, value in attrs}, self.current)
        self.current.children.append(element)
        if tag not in _VOID:
            self.current = element

    def handle_startendtag(self, tag, attrs):
        self.current.children.append(
            _Element(tag, {name: value or "" for name, value in attrs}, self.current))

    def handle_endtag(self, tag):
        element = self.current
        while element is not self.root and element.tag != tag:
            element = element.parent
        if element is not self.root:
            self.current = element.parent

    def handle_data(self, data):
        self.current.children.append(data)


def parse_html(source):
    builder = _TreeBuilder()
    builder.feed(source)
    builder.close()
    return builder.root


# Page furniture that is not content: permalink signs, notebook prompts and the
# hidden copies the copy buttons read.
_SKIP_TAGS = {"script", "style", "svg", "button", "template", "noscript", "link", "meta", "input"}
_SKIP_CLASSES = {"headerlink", "anchor-link", "jp-InputPrompt", "jp-OutputPrompt",
                 "zeroclipboard-container", "clipboard-copy-txt", "jp-Collapser"}
_BLOCKS = {"p", "div", "section", "article", "pre", "ul", "ol", "li", "table", "thead", "tbody",
           "tfoot", "tr", "th", "td", "blockquote", "h1", "h2", "h3", "h4", "h5", "h6", "hr",
           "dl", "dt", "dd", "details", "summary", "figure", "figcaption", "main", "header",
           "footer", "nav", "aside", "caption"}


def _skipped(element):
    return (element.tag in _SKIP_TAGS or bool(element.classes & _SKIP_CLASSES)
            or "hidden" in element.attrs)


def plain_text_raw(element):
    """The visible text of an element as written, for code blocks."""
    parts = []

    def walk(node):
        for child in node.children:
            if isinstance(child, str):
                parts.append(child)
            elif not _skipped(child):
                walk(child)

    walk(element)
    return "".join(parts)


def plain_text(element):
    """The visible text of an element, with spaces collapsed."""
    return re.sub(r"\s+", " ", plain_text_raw(element)).strip()


class MarkdownCopy:
    """Render a page's HTML as Markdown: headings, prose, lists, tables and code,
    with links made absolute and plots kept as images with their alt text."""

    def __init__(self, address):
        self.address = address

    def render(self, tree):
        text = "\n\n".join(block for block in self.blocks(tree) if block.strip())
        return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"

    def url(self, href):
        return urljoin(self.address, href) if href else href

    def blocks(self, element):
        out, run = [], []

        def flush():
            text = re.sub(r"[ \t]*\n[ \t]*", "\n", "".join(run))
            text = re.sub(r"[ \t]{2,}", " ", text).strip()
            if text:
                out.append(text)
            run.clear()

        for child in element.children:
            if isinstance(child, str):
                run.append(self.inline(child))
            elif _skipped(child):
                continue
            elif child.tag in _BLOCKS:
                flush()
                out.extend(self.block(child))
            else:
                run.append(self.inline(child))
        flush()
        return out

    def block(self, element):
        tag, classes = element.tag, element.classes
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            text = self.inline_children(element).strip()
            return [f"{'#' * int(tag[1])} {text}"] if text else []
        if tag == "p" and "admonition-title" in classes or tag in ("summary", "dt", "caption"):
            text = self.inline_children(element).strip()
            return [f"**{text}**"] if text else []
        if tag == "p":
            text = self.inline_children(element).strip()
            return [text] if text else []
        if tag == "pre":
            return [self.code(element)]
        if tag in ("ul", "ol"):
            return [self.list(element)]
        if tag == "table":
            return [self.table(element)]
        if tag == "hr":
            return ["---"]
        if tag == "blockquote" or tag == "details" or "admonition" in classes:
            inner = "\n\n".join(self.blocks(element))
            return ["\n".join(f"> {line}" if line else ">" for line in inner.splitlines())]
        return self.blocks(element)

    def inline_children(self, element):
        return re.sub(r"\s+", " ", "".join(self.inline(child) for child in element.children))

    def inline(self, node):
        if isinstance(node, str):
            return re.sub(r"\s+", " ", node)
        if _skipped(node):
            return ""
        tag = node.tag
        if tag == "br":
            return "\n"
        if tag == "img":
            source = node.attrs.get("src")
            return f"![{node.attrs.get('alt', '').strip()}]({self.url(source)})" if source else ""
        if tag == "code":
            text = plain_text(node)
            if not text:
                return ""
            fence = "``" if "`" in text else "`"
            return f"{fence}{text}{fence}"
        inner = "".join(self.inline(child) for child in node.children)
        if tag in ("strong", "b", "em", "i") and inner.strip():
            mark = "**" if tag in ("strong", "b") else "*"
            lead = " " if inner[:1].isspace() else ""
            tail = " " if inner[-1:].isspace() else ""
            return f"{lead}{mark}{inner.strip()}{mark}{tail}"
        if tag == "a":
            href = node.attrs.get("href")
            if not href or not inner.strip():
                return inner
            return f"[{inner.strip()}]({self.url(href)})"
        return inner

    def code(self, element):
        text = plain_text_raw(element).strip("\n")
        language = ""
        node = element
        for _ in range(4):
            if node is None:
                break
            for name in sorted(node.classes):
                if name.startswith(("language-", "hl-")):
                    language = name.split("-", 1)[1]
                elif name == "mermaid":
                    language = "mermaid"
            if language or node.inside({"jp-OutputArea"}):
                break
            node = node.parent
        if not language and element.inside({"jp-OutputArea"}):
            language = "text"
        fence = "~~~~" if "```" in text else "```"
        return f"{fence}{language}\n{text}\n{fence}"

    def list(self, element):
        ordered = element.tag == "ol"
        number = int(element.attrs.get("start") or 1)
        items = []
        for child in element.children:
            if not isinstance(child, _Element) or child.tag != "li":
                continue
            marker = f"{number}. " if ordered else "- "
            number += 1
            body = "\n".join(self.blocks(child)) or ""
            lines = body.splitlines() or [""]
            items.append(marker + lines[0] + "".join(
                f"\n{' ' * len(marker)}{line}" if line else "\n" for line in lines[1:]))
        return "\n".join(items)

    def table(self, element):
        rows = []
        for row in element.find("tr"):
            cells = [child for child in row.children
                     if isinstance(child, _Element) and child.tag in ("th", "td")]
            rows.append([
                " ".join(self.blocks(cell)).replace("\n", " ").replace("|", "\\|").strip()
                for cell in cells
            ])
        rows = [row for row in rows if row]
        if not rows:
            return ""
        width = max(len(row) for row in rows)
        rows = [row + [""] * (width - len(row)) for row in rows]
        lines = ["| " + " | ".join(rows[0]) + " |", "|" + "|".join([" --- "] * width) + "|"]
        lines += ["| " + " | ".join(row) + " |" for row in rows[1:]]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# After the build: shared files, Markdown copies, llms.txt and llms-full.txt


def write_build_files(site, base, config):
    for path, css in _BUILD.stylesheets.items():
        target = site / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(css, encoding="utf-8")
    for path, data in _BUILD.figures.items():
        target = site / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    for url, (_, _, _, copy) in _BUILD.pages.items():
        if url == "" or url.endswith("/"):
            (site / url / "index.html.md").write_text(copy, encoding="utf-8")
    image = ((config.get("extra") or {}).get("social_image") or {}).get("path")
    if image and not (site / image).is_file():
        raise PluginError(f"The link-preview picture is not in the built site: {image}")
    if _BUILD.nav is not None:
        index, full = llms_files(base, config)
        (site / "llms.txt").write_text(index, encoding="utf-8")
        (site / "llms-full.txt").write_text(full, encoding="utf-8")
        if len(full) > LLMS_FULL_LIMIT:
            raise PluginError(
                f"llms-full.txt has {len(full):,} characters, more than {LLMS_FULL_LIMIT:,}: "
                "take a page out of it (LLMS_FULL_NOTEBOOKS, LLMS_FULL_LEAVE_OUT, LLMS_OPTIONAL) or shorten one."
            )


def nav_pages(item):
    if item.is_page:
        yield item
    elif item.is_section:
        for child in item.children:
            yield from nav_pages(child)


def llms_files(base, config):
    """llms.txt lists the pages in nav order with their Markdown copies;
    llms-full.txt holds the core pages (see LLMS_FULL_NOTEBOOKS) in one file."""
    name = config.get("site_name") or "TimeGym"
    about = config.get("site_description") or ""
    version = (config.get("extra") or {}).get("timegym_version")
    sections, optional = [], []
    for item in _BUILD.nav.items:
        pages = [page for page in nav_pages(item)
                 if page.url in _BUILD.pages and not page.file.src_uri.startswith(UNLISTED)]
        if item.title in LLMS_OPTIONAL:
            optional += pages
        elif pages:
            sections.append((item.title, pages))

    def entry(page):
        _, title, description, _ = _BUILD.pages[page.url]
        line = f"- [{title}]({base}{page.url}index.html.md)"
        return f"{line}: {description}" if description else line

    documents = f"TimeGym {version}" if version else "TimeGym"
    lines = [f"# {name}", "", f"> {about}", "",
             f"These pages document {documents}, the version `pip install timegym` installs. "
             "Every page of the site has a Markdown copy at its address followed by "
             "`index.html.md`; the links below point to those copies. "
             f"[llms-full.txt]({base}llms-full.txt) holds the core pages in one file.", ""]
    for title, pages in sections:
        lines += [f"## {title}", "", *map(entry, pages), ""]
    if optional:
        lines += ["## Optional", "", *map(entry, optional), ""]

    core = [page for title, pages in sections for page in pages if core_page(title, page)]
    full = [f"# {name}: core documentation", "", f"> {about}", "",
            f"The core pages of the {documents} documentation, in one file. Each page starts "
            f"with its address. The full list of pages is in {base}llms.txt.", ""]
    for page in core:
        full += ["---", "", f"Source: {base}{page.url}", "", _BUILD.pages[page.url][3]]
    return "\n".join(lines), "\n".join(full)


def core_page(section, page):
    if page.file.src_uri.endswith(".ipynb"):
        return page.file.src_uri in LLMS_FULL_NOTEBOOKS
    return section != "Examples" and page.file.src_uri not in LLMS_FULL_LEAVE_OUT
