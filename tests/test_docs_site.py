"""E2E tests for `scripts/build_docs.py`: the built static documentation site.

Builds the site twice via `subprocess` and checks every scenario of
project rules: every navigation page and the
stylesheet are written, every page links the stylesheet and marks its own navigation entry
current, every relative link and `#anchor` resolves, the API reference matches signatures
taken independently from the source with `ast`, the instruments page has one section per
`requires.yaml`, no internal reference leaks into rendered text, no external stylesheet or
script is loaded, and two builds are byte-identical.
"""

from __future__ import annotations

import ast
import html
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "scripts" / "build_docs.py"

GUIDE_SLUGS = [
    "index",
    "quickstart",
    "showcase",
    "concepts",
    "running",
    "configuration",
    "models",
    "worlds",
    "instruments",
    "planning",
    "evidence",
    "training",
    "probes",
    "interventions",
    "lenses",
    "features",
    "symmetry",
    "contributing",
    "extending",
    "studies",
]
API_SLUGS = [
    "api-runner",
    "api-runs",
    "api-model",
    "api-env",
    "api-data",
    "api-artifacts",
    "api-benchmarks",
    "api-instruments",
    "api-train",
    "api-synthetic",
]
NAV_SLUGS = GUIDE_SLUGS + API_SLUGS

_TASK_PATTERN = re.compile(r"[Tt]ask \d")


class _PageParser(HTMLParser):
    """Collects ids, `<a>` hrefs, stylesheet/script urls, and visible text."""

    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.anchor_hrefs: list[str] = []
        self.img_srcs: list[str] = []
        self.current_anchor_hrefs: list[str] = []
        self.stylesheet_hrefs: list[str] = []
        self.external_asset_urls: list[str] = []
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        el_id = attr_map.get("id")
        if el_id:
            self.ids.add(el_id)
        if tag == "a":
            href = attr_map.get("href")
            if href:
                self.anchor_hrefs.append(href)
                if "current" in (attr_map.get("class") or "").split():
                    self.current_anchor_hrefs.append(href)
        elif tag == "link":
            href = attr_map.get("href")
            if href:
                self.stylesheet_hrefs.append(href)
                if urlsplit(href).scheme:
                    self.external_asset_urls.append(href)
        elif tag == "img":
            src = attr_map.get("src")
            if src:
                self.img_srcs.append(src)
                if urlsplit(src).scheme:
                    self.external_asset_urls.append(src)
        elif tag == "script":
            src = attr_map.get("src")
            if src and urlsplit(src).scheme:
                self.external_asset_urls.append(src)

    def handle_data(self, data: str) -> None:
        self._text.append(data)

    @property
    def text(self) -> str:
        return "".join(self._text)


def _parse(path: Path) -> _PageParser:
    parser = _PageParser()
    parser.feed(path.read_text())
    return parser


def _build(out_dir: Path) -> None:
    subprocess.run(
        [sys.executable, str(BUILDER), "--out", str(out_dir)],
        cwd=ROOT,
        check=True,
    )


def _find_function(path: Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in {path}")


def _expected_signature(node: ast.FunctionDef) -> str:
    text = f"{node.name}({ast.unparse(node.args)})"
    if node.returns is not None:
        text += f" -> {ast.unparse(node.returns)}"
    return html.escape(text)


@pytest.fixture(scope="module")
def built_sites(tmp_path_factory) -> tuple[Path, Path]:
    out1 = tmp_path_factory.mktemp("docs_build_1")
    out2 = tmp_path_factory.mktemp("docs_build_2")
    _build(out1)
    _build(out2)
    return out1, out2


def test_full_build_writes_every_nav_page_index_and_stylesheet(built_sites) -> None:
    out1, _ = built_sites
    assert (out1 / "index.html").exists()
    assert (out1 / "style.css").exists()
    for slug in NAV_SLUGS:
        assert (out1 / f"{slug}.html").exists(), f"missing {slug}.html"


def test_every_page_links_style_and_marks_current_nav(built_sites) -> None:
    out1, _ = built_sites
    for slug in NAV_SLUGS:
        parser = _parse(out1 / f"{slug}.html")
        assert "style.css" in parser.stylesheet_hrefs, f"{slug}.html does not link style.css"
        assert parser.current_anchor_hrefs == [f"{slug}.html"], (
            f"{slug}.html does not mark exactly its own nav entry current: "
            f"{parser.current_anchor_hrefs}"
        )


def test_relative_links_and_fragment_anchors_resolve(built_sites) -> None:
    out1, _ = built_sites
    id_cache: dict[Path, set[str]] = {}

    def ids_for(path: Path) -> set[str]:
        if path not in id_cache:
            id_cache[path] = _parse(path).ids if path.exists() else set()
        return id_cache[path]

    for slug in NAV_SLUGS:
        page_path = out1 / f"{slug}.html"
        parser = _parse(page_path)
        for href in parser.anchor_hrefs:
            parsed = urlsplit(href)
            if parsed.scheme:
                continue
            target_path = (out1 / parsed.path) if parsed.path else page_path
            assert target_path.exists(), f"{slug}.html links to missing target {href!r}"
            if parsed.fragment:
                assert parsed.fragment in ids_for(target_path), (
                    f"{slug}.html links to missing anchor #{parsed.fragment} in {target_path.name}"
                )
        for src in parser.img_srcs:
            parsed = urlsplit(src)
            if parsed.scheme:
                continue
            asset_path = out1 / parsed.path
            assert asset_path.exists(), f"{slug}.html embeds missing local asset {src!r}"


def test_api_runner_page_contains_source_signatures(built_sites) -> None:
    out1, _ = built_sites
    schema_path = ROOT / "src" / "worldmodel_dx" / "core" / "runner" / "schema.py"
    run_path = ROOT / "src" / "worldmodel_dx" / "core" / "runner" / "run.py"
    parse_run = _find_function(schema_path, "parse_run")
    run_resolved = _find_function(run_path, "run_resolved")
    content = (out1 / "api-runner.html").read_text()
    assert _expected_signature(parse_run) in content
    assert _expected_signature(run_resolved) in content


def test_api_instruments_page_has_one_section_per_requires_yaml(built_sites) -> None:
    out1, _ = built_sites
    requires_files = sorted(
        (ROOT / "src" / "worldmodel_dx" / "instruments").glob("*/*/requires.yaml")
    )
    assert requires_files, "no requires.yaml found under src/worldmodel_dx/instruments"
    content = (out1 / "api-instruments.html").read_text()
    for req in requires_files:
        name = f"{req.parent.parent.name}/{req.parent.name}"
        anchor = name.replace("/", "-")
        assert f'id="{anchor}"' in content, f"instruments page missing section for {name}"


def test_rendered_text_has_no_internal_references(built_sites) -> None:
    out1, _ = built_sites
    for slug in NAV_SLUGS:
        text = _parse(out1 / f"{slug}.html").text
        assert "ADR-" not in text, f"{slug}.html leaks an ADR citation"
        assert "design decision" not in text, f"{slug}.html leaks a design-decision citation"
        assert "2e5abcb" not in text, f"{slug}.html leaks the origin commit id"
        assert not _TASK_PATTERN.search(text), f"{slug}.html leaks a task citation"


def test_no_external_stylesheet_or_script(built_sites) -> None:
    out1, _ = built_sites
    for slug in NAV_SLUGS:
        parser = _parse(out1 / f"{slug}.html")
        assert parser.external_asset_urls == [], (
            f"{slug}.html loads an external asset: {parser.external_asset_urls}"
        )


def test_two_builds_are_byte_identical(built_sites) -> None:
    out1, out2 = built_sites
    files1 = sorted(p.relative_to(out1) for p in out1.rglob("*") if p.is_file())
    files2 = sorted(p.relative_to(out2) for p in out2.rglob("*") if p.is_file())
    assert files1 == files2
    for rel in files1:
        assert (out1 / rel).read_bytes() == (out2 / rel).read_bytes(), f"{rel} differs"


_README_REF = re.compile(r'(?:src="|\]\()((?:docs|assets)/[^")\s]+)')


def _not_ignored(path: Path) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", str(path.relative_to(ROOT))],
        cwd=ROOT,
        check=False,
    )
    return result.returncode == 1


def test_every_readme_image_exists_and_is_not_git_ignored() -> None:
    refs = _README_REF.findall((ROOT / "README.md").read_text())
    assert refs, "README.md references no local images"
    for ref in refs:
        path = ROOT / ref
        assert path.exists(), f"README.md references missing image {ref!r}"
        assert _not_ignored(path), f"README.md image {ref!r} is git-ignored"
