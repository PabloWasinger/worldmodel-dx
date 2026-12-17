"""`scripts/build_docs.py`: build the static documentation site into `docs/site/_build/`.

Wraps the hand-written page fragments in `docs/site/pages/*.html` in a common layout (top
bar, left navigation, "On this page", previous/next) and generates the API reference from
the docstrings and signatures under `src/worldmodel_dx/` with `ast`, so building never
imports the package. Internal cross-references in docstrings (design records, plan
citations, the origin commit id) are dropped from the rendered text with a fixed pattern
list. Standard library only, no network, deterministic output: two builds of the same tree
are byte-identical.

Usage: `uv run python scripts/build_docs.py [--out DIR]`
"""

from __future__ import annotations

import argparse
import ast
import html
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "worldmodel_dx"
SITE_DIR = ROOT / "docs" / "site"
PAGES_DIR = SITE_DIR / "pages"
ASSETS_DIR = SITE_DIR / "assets"
STYLE_SRC = SITE_DIR / "style.css"
DEFAULT_OUT = SITE_DIR / "_build"

VERSION = "0.1.0"

# ---------------------------------------------------------------- autodoc


def inline(text: str) -> str:
    """Escape `text` and render single/double backtick spans as `<code>`."""
    text = html.escape(text, quote=False)
    return re.sub(r"``?([^`]+?)``?", r"<code>\1</code>", text)


# Internal cross-references (design records, plan and spec citations, porting provenance,
# the origin commit) that mean nothing to a reader of the docs.
_REF = re.compile(
    r"ADR-\d|\bdesign\b|\bdecisions?\b|[Tt]asks? \d|tasks?\.md|spec\.md|\bproposal\b"
    r"|WMDX_LEGACY|2e5abcb|judgment call|port-|add-[a-z]|fix-[a-z]"
    r"|generalize-|retire-|\bchange\b|\borigin\b|VENDORED"
)
_REF_SENTENCE = re.compile(
    r"^(Populated by|Implements task|Ported from|Ports |Skeleton by|Arrives with|Added by)"
    r"|[Tt]asks? \d|design decision|ADR-\d|2e5abcb|WMDX_LEGACY"
)


def strip_refs(text: str) -> str:
    """Drop parentheticals and sentences that only point at internal records."""
    out: list[str] = []
    i = 0
    while i < len(text):
        if text[i] == "(":
            depth, j = 0, i
            while j < len(text):
                depth += text[j] == "("
                depth -= text[j] == ")"
                if depth == 0:
                    break
                j += 1
            group = text[i : j + 1]
            if _REF.search(group):
                while out and out[-1] == " ":
                    out.pop()
                i = j + 1
                continue
        out.append(text[i])
        i += 1
    text = "".join(out)
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z`])", text)
    text = " ".join(s for s in sentences if not _REF_SENTENCE.search(s))
    text = re.sub(r"\s+([.,;:])", r"\1", text)
    text = re.sub(r"\(\s*\)", "", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def paragraphs(doc: str | None, n: int = 1) -> str:
    """Render the first `n` paragraphs of a docstring as `<p>` elements, refs stripped."""
    if not doc:
        return ""
    paras = [strip_refs(" ".join(p.split())) for p in re.split(r"\n\s*\n", doc.strip())]
    paras = [p for p in paras if p and not p.endswith(":")]
    return "".join(f"<p>{inline(p)}</p>" for p in paras[:n])


def signature(node: ast.FunctionDef, *, drop_self: bool = False) -> str:
    """`name(args) -> ret` as written in the source, via `ast.unparse`."""
    args = node.args
    if drop_self and args.args and args.args[0].arg in ("self", "cls"):
        rest = args.args[1:]
        args = ast.arguments(
            posonlyargs=args.posonlyargs,
            args=rest,
            vararg=args.vararg,
            kwonlyargs=args.kwonlyargs,
            kw_defaults=args.kw_defaults,
            kwarg=args.kwarg,
            defaults=args.defaults[-len(rest) :] if rest and args.defaults else [],
        )
    text = f"{node.name}({ast.unparse(args)})"
    if node.returns is not None:
        text += f" -> {ast.unparse(node.returns)}"
    return text


def module_name(path: Path) -> str:
    rel = path.relative_to(SRC.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def render_obj(node: ast.AST, mod: str) -> str:
    full = f"{mod}.{node.name}"
    if isinstance(node, ast.FunctionDef):
        body = paragraphs(ast.get_docstring(node)) or "<p class=muted>No docstring.</p>"
        return (
            f'<dl class="api"><dt id="{full}"><span class="kw">def</span> '
            f"{html.escape(signature(node))}</dt><dd>{body}</dd></dl>"
        )
    bases = ", ".join(ast.unparse(b) for b in node.bases)
    head = f"{node.name}({bases})" if bases else node.name
    parts = [
        f'<dl class="api"><dt id="{full}"><span class="kw">class</span> '
        f"{html.escape(head)}</dt><dd>",
        paragraphs(ast.get_docstring(node)) or "",
    ]
    fields = [
        f"<li><code>{html.escape(ast.unparse(s.target))}: "
        f"{html.escape(ast.unparse(s.annotation))}"
        + (f" = {html.escape(ast.unparse(s.value))}" if s.value is not None else "")
        + "</code></li>"
        for s in node.body
        if isinstance(s, ast.AnnAssign) and not ast.unparse(s.target).startswith("_")
    ]
    if fields:
        parts.append('<p class="label">Fields</p><ul class="fields">' + "".join(fields) + "</ul>")
    for s in node.body:
        if isinstance(s, ast.FunctionDef) and not s.name.startswith("_"):
            parts.append(
                f'<dl class="api method"><dt><span class="kw">def</span> '
                f"{html.escape(signature(s, drop_self=True))}</dt>"
                f"<dd>{paragraphs(ast.get_docstring(s))}</dd></dl>"
            )
    parts.append("</dd></dl>")
    return "".join(parts)


def autodoc(rel_paths: list[str], only: dict[str, set[str]] | None = None) -> tuple[str, list]:
    """HTML for the public API of each module, and TOC entries."""
    out: list[str] = []
    toc: list[tuple[str, str]] = []
    for rel in rel_paths:
        path = SRC / rel
        tree = ast.parse(path.read_text())
        mod = module_name(path)
        anchor = mod.replace(".", "-")
        toc.append((anchor, mod.removeprefix("worldmodel_dx.")))
        out.append(f'<h2 id="{anchor}"><code>{mod}</code></h2>')
        out.append(f'<p class="src">Source: <code>src/worldmodel_dx/{rel}</code></p>')
        out.append(paragraphs(ast.get_docstring(tree), 1))
        wanted = only.get(rel) if only else None
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef | ast.ClassDef):
                continue
            if node.name.startswith("_") or (wanted is not None and node.name not in wanted):
                continue
            out.append(render_obj(node, mod))
    return "\n".join(out), toc


def instruments_reference() -> tuple[str, list]:
    out: list[str] = []
    toc: list[tuple[str, str]] = []
    root = SRC / "instruments"
    for req in sorted(root.glob("*/*/requires.yaml")):
        d = req.parent
        name = f"{d.parent.name}/{d.name}"
        anchor = name.replace("/", "-")
        toc.append((anchor, name))
        out.append(f'<h2 id="{anchor}"><code>{name}</code></h2>')
        out.append(f'<p class="src">Source: <code>src/worldmodel_dx/instruments/{name}/</code></p>')
        tree = ast.parse((d / "measure.py").read_text())
        out.append(paragraphs(ast.get_docstring(tree), 1))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "measure":
                out.append(render_obj(node, module_name(d / "measure.py")))
        ctrl = d / "controls.py"
        if ctrl.exists():
            ctree = ast.parse(ctrl.read_text())
            names = [
                n.name
                for n in ctree.body
                if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")
            ]
            out.append(
                '<p class="label">Controls</p><p>'
                + ", ".join(f"<code>{n}</code>" for n in names)
                + "</p>"
            )
        body = "\n".join(
            line for line in req.read_text().splitlines() if not line.lstrip().startswith("#")
        ).strip()
        out.append('<p class="label">requires.yaml</p>')
        out.append(f'<pre><code class="yaml">{html.escape(body)}</code></pre>')
    return "\n".join(out), toc


API: dict[str, tuple[str, list[str], dict[str, set[str]] | None]] = {
    "api-runner": (
        "Runner",
        [
            "__init__.py",
            "cli.py",
            "core/runner/schema.py",
            "core/runner/run.py",
            "core/runner/resolve.py",
            "core/runner/registry.py",
        ],
        {
            "__init__.py": {"run", "render_report"},
            "cli.py": {"main", "resolve_configs_root", "parse_index_filters"},
            "core/runner/schema.py": {
                "Budget",
                "MetricAddress",
                "ExecutionRunSpec",
                "ArtifactRun",
                "InstrumentRun",
                "EvalSuiteRun",
                "InterpSuiteRun",
                "StudyRun",
                "parse_run",
            },
            "core/runner/run.py": None,
            "core/runner/resolve.py": None,
            "core/runner/registry.py": None,
        },
    ),
    "api-runs": (
        "Runs and reports",
        [
            "core/runs/spec.py",
            "core/runs/records.py",
            "core/runs/index.py",
            "core/runs/provenance.py",
            "core/runs/legacy.py",
            "report/__init__.py",
            "report/study.py",
        ],
        None,
    ),
    "api-model": (
        "Models",
        [
            "protocols.py",
            "core/model/protocol.py",
            "core/model/families/lewm/adapter.py",
            "core/model/families/lewm/loading.py",
            "core/model/adapters/synthetic.py",
            "core/model/hooks.py",
            "core/model/sites.py",
            "core/model/views.py",
            "core/model/interventions.py",
            "core/model/units.py",
            "core/model/jspace.py",
            "core/model/backbones/recipe.py",
            "core/model/backbones/skeletons.py",
            "core/model/backbones/adapter.py",
        ],
        None,
    ),
    "api-env": (
        "Environments",
        [
            "core/env/protocol.py",
            "core/env/adapters/pusht.py",
            "core/env/adapters/synthetic.py",
            "core/env/adapters/dmcontrol.py",
            "core/env/adapters/reacher.py",
        ],
        None,
    ),
    "api-data": (
        "Data",
        [
            "core/data/manifest.py",
            "core/data/composition.py",
            "core/data/windows.py",
            "core/data/collect.py",
        ],
        None,
    ),
    "api-artifacts": (
        "Artifacts",
        [
            "core/artifacts/store.py",
            "core/artifacts/identity.py",
            "core/artifacts/output_schema.py",
            "core/artifacts/latents.py",
            "core/artifacts/rollouts.py",
            "core/artifacts/transitions.py",
            "core/artifacts/surprise.py",
            "core/artifacts/plans/producer.py",
            "core/artifacts/plans/contracts.py",
            "core/artifacts/activations.py",
            "core/artifacts/heads.py",
            "core/artifacts/linear_fit.py",
            "core/artifacts/targets.py",
            "core/artifacts/jacobian_lens.py",
            "core/artifacts/exemplars.py",
            "core/artifacts/sae.py",
            "core/artifacts/inlp.py",
            "core/artifacts/transformed_pairs.py",
        ],
        None,
    ),
    "api-benchmarks": (
        "Benchmarks",
        [
            "core/benchmarks/protocol.py",
            "core/benchmarks/manifest.py",
            "core/benchmarks/registry.py",
            "benchmarks/synthetic.py",
        ],
        None,
    ),
    "api-train": (
        "Training",
        [
            "train/run.py",
            "train/schema.py",
            "train/build.py",
            "train/module.py",
            "train/init_from.py",
        ],
        None,
    ),
    "api-synthetic": (
        "Synthetic fixture",
        [
            "synthetic/config.py",
            "synthetic/world.py",
            "synthetic/model.py",
            "synthetic/oracle.py",
            "synthetic/data.py",
            "synthetic/layered.py",
            "synthetic/linear.py",
        ],
        None,
    ),
}

# ---------------------------------------------------------------- navigation

NAV = [
    (
        "Getting started",
        [
            ("index", "Overview"),
            ("quickstart", "Quickstart"),
            ("showcase", "End-to-end walkthrough"),
        ],
    ),
    (
        "Concepts & evaluation",
        [
            ("concepts", "Core concepts"),
            ("models", "Models, backbones & sites"),
            ("worlds", "Worlds, datasets & benchmarks"),
            ("instruments", "Instruments"),
            ("planning", "Planning evaluation"),
            ("evidence", "Evidence & inference"),
            ("running", "Running experiments"),
            ("studies", "Suites & studies"),
            ("configuration", "Configuration"),
            ("training", "Training LeWM"),
        ],
    ),
    (
        "Interpretability",
        [
            ("probes", "Probing & INLP"),
            ("lenses", "Lenses & attribution"),
            ("interventions", "Causal interventions"),
            ("features", "Features, exemplars & SAEs"),
            ("symmetry", "Equivariance & symmetry"),
        ],
    ),
    (
        "Extending & community",
        [
            ("extending", "Extending worldmodel-dx"),
            ("contributing", "Contributing"),
        ],
    ),
    (
        "API reference",
        [
            ("api-runner", "Runner"),
            ("api-runs", "Runs and reports"),
            ("api-model", "Models"),
            ("api-env", "Environments"),
            ("api-data", "Data"),
            ("api-artifacts", "Artifacts"),
            ("api-benchmarks", "Benchmarks"),
            ("api-instruments", "Instruments"),
            ("api-train", "Training"),
            ("api-synthetic", "Synthetic fixture"),
        ],
    ),
]

TITLES = {slug: title for _, items in NAV for slug, title in items}

TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · worldmodel-dx {version}</title>
<link rel="icon" type="image/svg+xml" href="assets/logo.svg">
<link rel="stylesheet" href="style.css">
<script>
(function () {{
  try {{
    var saved = localStorage.getItem('wmdx-theme');
    if (saved === 'slate') document.documentElement.setAttribute('data-theme', 'slate');
  }} catch (e) {{}}
}})();
</script>
</head>
<body>
<header class="topbar">
  <button class="nav-toggle" aria-label="Toggle navigation" \
onclick="document.body.classList.toggle('nav-open')">☰</button>
  <a class="brand-link" href="index.html">
    <img class="brand-mark" src="assets/logo.svg" alt="">
    <span>worldmodel-dx</span>
  </a>
  <span class="version">v{version}</span>
  <span class="topbar-tagline">Latent World Models · Eval &amp; Interp</span>
  <button type="button" class="theme-toggle" id="wmdx-theme-btn"
          aria-label="Switch paper and slate theme">Slate</button>
</header>
<div class="layout">
<nav class="sidebar" aria-label="Site">
{nav}
</nav>
<main class="content">
{body}
<nav class="pager">{prev}{next}</nav>
<footer>worldmodel-dx {version} · MIT License · Self-contained static documentation.</footer>
</main>
<aside class="toc" aria-label="On this page">
<p class="toc-title">On this page</p>
<ul>{toc}</ul>
</aside>
</div>
<script>
(function () {{
  var themeBtn = document.getElementById('wmdx-theme-btn');
  function syncThemeLabel() {{
    if (!themeBtn) return;
    var isSlate = document.documentElement.getAttribute('data-theme') === 'slate';
    themeBtn.textContent = isSlate ? 'Paper' : 'Slate';
  }}
  syncThemeLabel();
  if (themeBtn) {{
    themeBtn.addEventListener('click', function () {{
      var isSlate = document.documentElement.getAttribute('data-theme') === 'slate';
      if (isSlate) {{
        document.documentElement.removeAttribute('data-theme');
        try {{ localStorage.setItem('wmdx-theme', 'paper'); }} catch (e) {{}}
      }} else {{
        document.documentElement.setAttribute('data-theme', 'slate');
        try {{ localStorage.setItem('wmdx-theme', 'slate'); }} catch (e) {{}}
      }}
      syncThemeLabel();
    }});
  }}
  document.querySelectorAll('.code-tabs').forEach(function (group) {{
    var buttons = group.querySelectorAll('.tab-btn');
    var panels = group.querySelectorAll('.tab-panel');
    buttons.forEach(function (btn, idx) {{
      btn.addEventListener('click', function () {{
        buttons.forEach(function (b) {{
          b.classList.remove('active');
          b.setAttribute('aria-selected', 'false');
        }});
        panels.forEach(function (p) {{ p.classList.remove('active'); }});
        btn.classList.add('active');
        btn.setAttribute('aria-selected', 'true');
        if (panels[idx]) panels[idx].classList.add('active');
      }});
    }});
  }});
  document.querySelectorAll('pre').forEach(function (pre) {{
    var code = pre.querySelector('code');
    if (!code || !navigator.clipboard) return;
    var btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'copy-btn';
    btn.textContent = 'Copy';
    btn.addEventListener('click', function () {{
      navigator.clipboard.writeText(code.innerText).then(function () {{
        btn.textContent = 'Copied';
        setTimeout(function () {{ btn.textContent = 'Copy'; }}, 1400);
      }});
    }});
    pre.appendChild(btn);
  }});
}})();
</script>
</body>
</html>
"""


def nav_html(current: str) -> str:
    out = []
    for section, items in NAV:
        out.append(f'<p class="nav-caption">{section}</p><ul>')
        for slug, title in items:
            cls = ' class="current"' if slug == current else ""
            out.append(f'<li><a href="{slug}.html"{cls}>{title}</a></li>')
        out.append("</ul>")
    return "\n".join(out)


def toc_from_body(body: str) -> list:
    return re.findall(r'<h2 id="([^"]+)">(.*?)</h2>', body)


def load_pages() -> dict[str, str]:
    """Read each hand-written page fragment from `docs/site/pages/<slug>.html`."""
    return {
        slug: (PAGES_DIR / f"{slug}.html").read_text()
        for slug in TITLES
        if not slug.startswith("api-")
    }


def build(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(STYLE_SRC, out / "style.css")
    if ASSETS_DIR.exists():
        assets_out = out / "assets"
        assets_out.mkdir(parents=True, exist_ok=True)
        for src_file in sorted(ASSETS_DIR.iterdir()):
            if src_file.is_file():
                shutil.copyfile(src_file, assets_out / src_file.name)

    order = [slug for _, items in NAV for slug, _ in items]
    bodies: dict[str, tuple[str, list]] = {}
    for slug, body in load_pages().items():
        bodies[slug] = (body, toc_from_body(body))
    for slug, (title, mods, only) in API.items():
        html_body, toc = autodoc(mods, only)
        intro = (
            f'<h1>{title}</h1><p class="lead">API reference generated from the '
            "docstrings in <code>src/worldmodel_dx/</code>.</p>"
        )
        bodies[slug] = (intro + html_body, toc)
    instruments_html, instruments_toc = instruments_reference()
    intro = (
        '<h1>Instruments</h1><p class="lead">The <code>measure</code> signature, '
        "controls and <code>requires.yaml</code> of every instrument.</p>"
    )
    bodies["api-instruments"] = (intro + instruments_html, instruments_toc)

    for i, slug in enumerate(order):
        body, toc = bodies[slug]
        if i > 0:
            prev_slug = order[i - 1]
            prev = (
                f'<a class="prev" href="{prev_slug}.html">'
                f"<span>Previous</span>{TITLES[prev_slug]}</a>"
            )
        else:
            prev = "<span></span>"
        if i + 1 < len(order):
            next_slug = order[i + 1]
            nxt = (
                f'<a class="next" href="{next_slug}.html"><span>Next</span>{TITLES[next_slug]}</a>'
            )
        else:
            nxt = "<span></span>"
        toc_html = "".join(
            f'<li><a href="#{anchor}">{re.sub("<[^>]+>", "", title)}</a></li>'
            for anchor, title in toc
        )
        page = TEMPLATE.format(
            title=TITLES[slug],
            version=VERSION,
            nav=nav_html(slug),
            body=body,
            prev=prev,
            next=nxt,
            toc=toc_html,
        )
        (out / f"{slug}.html").write_text(page)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="build_docs.py", description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"output directory (default: {DEFAULT_OUT.relative_to(ROOT)})",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    build(args.out)
    print(f"wrote {len(TITLES)} pages to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
