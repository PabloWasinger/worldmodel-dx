"""Docs-site media survives the build and the public export.

The public repository is produced from git-tracked files only, so a figure, video or poster
that `.gitignore` matches is silently dropped from the published site.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "scripts" / "build_docs.py"
SITE = ROOT / "docs" / "site"
_MEDIA_REF = re.compile(r'(?:src|poster)="([^"]+)"')


def _not_ignored(path: Path) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", str(path.relative_to(ROOT))],
        cwd=ROOT,
        check=False,
    )
    return result.returncode == 1


@pytest.fixture(scope="module")
def built_site(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("docs_media_build")
    subprocess.run([sys.executable, str(BUILDER), "--out", str(out)], cwd=ROOT, check=True)
    return out


def test_every_page_media_reference_is_bundled_and_not_git_ignored(built_site: Path) -> None:
    pages = sorted(built_site.glob("*.html"))
    refs = [(p.name, ref) for p in pages for ref in _MEDIA_REF.findall(p.read_text())]
    local = [(page, ref) for page, ref in refs if not urlsplit(ref).scheme]
    assert local, "no page references local media"
    for page, ref in local:
        assert (built_site / ref).exists(), f"{page} references missing media {ref!r}"
        source = SITE / ref
        assert source.exists(), f"{page} media {ref!r} has no source file under docs/site/"
        assert _not_ignored(source), (
            f"{page} media {ref!r} is git-ignored, so the public export drops it"
        )
