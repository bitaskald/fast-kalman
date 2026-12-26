#!/usr/bin/env python3
"""Static HTML generator for fast-kalman docs.

Reads docs/*.md and assets, emits the committed html/ deployment tree used by
Cloudflare. The hand-built html/index.html is the project homepage;
docs/index.md is rendered to html/docs.html so rebuilding documentation never
replaces the custom landing page. The build also copies llms.txt into html/ so
the deployed site exposes it at /llms.txt per the llmstxt.org spec, then checks
that the generated pages and the homepage's local targets are all present.

Requirements
------------

This script depends on the `markdown` PyPI package and its `extra` extension.
Install with:

    pip install -r tools/docs-requirements.txt

Usage
-----

    python3 tools/build_html_docs.py [--out html] [--source docs]

The generator is intentionally small. It does not try to be a Sphinx
replacement. If you want fancier output, port to mkdocs / pdoc / hatch-docs.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit


def fail(message: str) -> "NoReturn":  # type: ignore[name-defined]
    print(f"build_html_docs.py: {message}", file=sys.stderr)
    sys.exit(1)


try:
    import markdown
except ImportError:
    fail(
        "the `markdown` package is required.\n"
        "Install with: pip install -r tools/docs-requirements.txt"
    )


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = REPO_ROOT / "docs"
DEFAULT_OUT = REPO_ROOT / "html"


# Pages to wire into the sidebar nav, in display order. Anything else under
# docs/ that's a .md file gets a page too but isn't in the sidebar — useful for
# linkable-but-not-front-matter pages.
NAV = [
    ("index.md", "Overview"),
    ("getting-started.md", "Getting started"),
    ("filters.md", "Filter catalog"),
    ("python-api.md", "Python API"),
    ("cpp-api.md", "C++ API"),
    ("smoother.md", "Smoother"),
    ("bank.md", "Bank"),
    ("tuning.md", "Tuning"),
    ("dispatch.md", "Dispatch"),
    ("build.md", "Build"),
    ("benchmarks.md", "Benchmarks"),
]


def output_name(source_name: str) -> str:
    """Map the docs overview away from the hand-built site landing page."""
    if source_name == "index.md":
        return "docs.html"
    return source_name.replace(".md", ".html")


STYLE = """\
:root {
  --ink: #261f17;
  --paper: #eadfc8;
  --panel: #f7efdf;
  --rule: #8b724d;
  --green: #4f6f2f;
  --green-dark: #22331b;
  --gold: #b18a43;
  --link: #5b6f24;
  --bark: #4a3524;
  --code-bg: #efe4cb;
  --code-ink: #2a2418;
}

html {
  background: #3f3527;
}

body {
  margin: 0;
  color: var(--ink);
  background:
    linear-gradient(90deg, rgba(236, 222, 188, .055) 1px, transparent 1px),
    linear-gradient(180deg, rgba(236, 222, 188, .045) 1px, transparent 1px),
    #3f3527;
  background-size: 18px 18px;
  font-family: "IBM Plex Serif", Georgia, "Times New Roman", serif;
  font-size: 17px;
  line-height: 1.55;
}

a {
  color: var(--link);
  font-weight: 600;
  text-decoration: none;
  border-bottom: 1px solid rgba(91, 111, 36, .3);
}

a:visited {
  color: #6b4f25;
  border-bottom-color: rgba(107, 79, 37, .3);
}

a:hover {
  color: var(--green-dark);
  background: #d9caa8;
  border-bottom-color: transparent;
}

.page {
  width: 880px;
  max-width: calc(100% - 24px);
  margin: 24px auto;
  background: var(--paper);
  border: 3px double var(--rule);
  box-shadow: 12px 12px 0 rgba(28, 19, 10, .45);
}

.masthead {
  padding: 28px 32px 24px;
  color: #f6f6f4;
  background:
    radial-gradient(circle at top right, rgba(177, 138, 67, .42), transparent 34%),
    linear-gradient(135deg, var(--green), var(--bark));
  border-bottom: 5px solid var(--gold);
}

.masthead h1 {
  margin: 0;
  font-size: clamp(34px, 7vw, 56px);
  line-height: .95;
  letter-spacing: -.04em;
}

.masthead h1 a {
  color: inherit;
  border-bottom: none;
  text-decoration: none;
}

.masthead h1 a:hover { background: transparent; }

.masthead .tagline {
  margin: 12px 0 0;
  font-size: 17px;
  font-weight: 500;
  color: #f0e7cf;
}

.masthead a,
.masthead a:visited {
  color: #fff;
  border-bottom-color: rgba(255, 255, 255, .35);
}

.masthead a:hover {
  color: #fff;
  background: rgba(255, 255, 255, .08);
  border-bottom-color: #fff;
}

.nav {
  padding: 10px 32px;
  background: #dfd0af;
  border-bottom: 1px solid var(--rule);
  font-size: 14px;
}

.nav a {
  margin-right: 18px;
  color: var(--green-dark);
  text-transform: uppercase;
  letter-spacing: .07em;
  font-weight: 700;
  border-bottom: 2px solid transparent;
  padding-bottom: 2px;
  white-space: nowrap;
}

.nav a:hover {
  background: rgba(255, 255, 255, .35);
  border-bottom-color: var(--gold);
}

.nav a.current {
  color: var(--green-dark);
  border-bottom: 2px solid var(--gold);
}

.nav .github {
  float: right;
  margin-right: 0;
}

.content {
  padding: 26px 36px 36px;
  background: var(--panel);
  clear: both;
}

.content > :first-child { margin-top: 0; }

h1, h2, h3, h4, h5, h6 {
  color: var(--green-dark);
  letter-spacing: -.015em;
  font-weight: 700;
}

.content h1 {
  margin: 32px 0 10px;
  padding-bottom: 6px;
  border-bottom: 2px solid var(--rule);
  font-size: 30px;
}

.content h2 {
  margin: 28px 0 10px;
  padding-bottom: 4px;
  border-bottom: 1px solid var(--rule);
  font-size: 24px;
}

.content h3 {
  margin: 22px 0 6px;
  font-size: 20px;
  color: var(--bark);
}

.content h4 {
  margin: 18px 0 4px;
  font-size: 17px;
  color: var(--bark);
}

p { margin: 0 0 14px; }

ul, ol {
  margin: 8px 0 16px;
  padding-left: 26px;
}

li { margin: 6px 0; }

code {
  background: var(--code-bg);
  color: var(--code-ink);
  padding: 1px 5px;
  border: 1px solid rgba(139, 114, 77, .3);
  border-radius: 3px;
  font-family: "IBM Plex Mono", "JetBrains Mono", Menlo, Consolas, monospace;
  font-size: .92em;
}

pre {
  margin: 14px 0 18px;
  padding: 14px 18px;
  background: #1f3019;
  color: #f1e6c8;
  border: 1px solid var(--bark);
  border-left: 4px solid var(--gold);
  border-radius: 3px;
  overflow-x: auto;
  font-family: "IBM Plex Mono", "JetBrains Mono", Menlo, Consolas, monospace;
  font-size: 14px;
  line-height: 1.5;
  box-shadow: inset 0 0 0 1px rgba(177, 138, 67, .15);
}

pre code {
  background: transparent;
  border: 0;
  color: inherit;
  padding: 0;
  font-size: inherit;
  border-radius: 0;
}

blockquote {
  margin: 14px 0;
  padding: 8px 16px;
  border-left: 4px solid var(--gold);
  background: rgba(177, 138, 67, .08);
  color: var(--bark);
  font-style: italic;
}

hr {
  margin: 28px 0;
  border: 0;
  border-top: 2px double var(--rule);
}

table {
  width: 100%;
  margin: 16px 0 22px;
  border-collapse: collapse;
  border: 1px solid var(--rule);
  background: #efe4cb;
  font-size: 15px;
}

th, td {
  padding: 8px 10px;
  border-right: 1px solid #bda77c;
  border-bottom: 1px solid #bda77c;
  text-align: start;
  vertical-align: top;
}

th {
  color: #f8f6f2;
  background: var(--green);
  font-weight: 700;
  letter-spacing: .03em;
}

th:last-child, td:last-child { border-right: 0; }
tr:last-child td { border-bottom: 0; }

td[align="right"], th[align="right"] { text-align: end; }
td[align="center"], th[align="center"] { text-align: center; }

img {
  max-width: 100%;
  height: auto;
  border: 1px solid var(--rule);
  background: var(--paper);
  padding: 4px;
  box-shadow: 4px 4px 0 rgba(28, 19, 10, .25);
}

strong, b { color: var(--bark); }
em, i { color: var(--green-dark); }

.footer {
  padding: 14px 32px;
  color: #f7f6f3;
  background: #1f3019;
  border-top: 3px solid var(--gold);
  font-size: 14px;
  text-align: center;
}

.footer a, .footer a:visited {
  color: #d9caa8;
  border-bottom-color: rgba(217, 202, 168, .35);
}

.footer a:hover {
  color: #fff;
  background: transparent;
  border-bottom-color: #fff;
}

@media (max-width: 720px) {
  body { font-size: 16px; }
  .page {
    margin: 12px auto;
    max-width: calc(100% - 14px);
    box-shadow: 6px 6px 0 rgba(0, 0, 0, .25);
  }
  .masthead, .nav, .content, .footer {
    padding-left: 18px;
    padding-right: 18px;
  }
  .content h1 { font-size: 26px; }
  .content h2 { font-size: 21px; }
  pre { font-size: 13px; padding: 12px 14px; }
  table { font-size: 13px; }
  .nav a {
    display: inline-block;
    margin: 4px 8px 4px 0;
  }
  .nav .github { float: none; }
}

/* Modern scholarly documentation theme. These rules intentionally sit after
   the original theme so existing generated markup remains backward-compatible. */
:root {
  --ink: #17212b;
  --ink-soft: #34424f;
  --paper: #f4f3ef;
  --panel: #fbfaf7;
  --rule: #cbd1d5;
  --green: #255f7d;
  --green-dark: #173f55;
  --gold: #9b3047;
  --link: #173f55;
  --bark: #34424f;
  --code-bg: #e9eef0;
  --code-ink: #17212b;
  --muted: #66727d;
  --accent: #9b3047;
  --serif: "Source Serif 4", Charter, "Iowan Old Style", Georgia, serif;
  --sans: "IBM Plex Sans", Inter, ui-sans-serif, system-ui, sans-serif;
  --mono: "IBM Plex Mono", "SFMono-Regular", Consolas, monospace;
}

html { background: var(--paper); }

body {
  color: var(--ink);
  background:
    linear-gradient(rgba(23, 33, 43, .025) 1px, transparent 1px),
    var(--paper);
  background-size: 100% 32px;
  font-family: var(--serif);
  font-size: 17px;
  line-height: 1.65;
  text-rendering: optimizeLegibility;
}

::selection { color: white; background: var(--accent); }

a, a:visited {
  color: var(--link);
  border-bottom: 0;
  font-weight: 500;
  text-decoration: underline;
  text-decoration-color: rgba(37, 95, 125, .38);
  text-decoration-thickness: 1px;
  text-underline-offset: .2em;
}

a:hover, a:visited:hover {
  color: #722036;
  background: transparent;
  text-decoration-color: currentColor;
}

.page {
  width: 1080px;
  max-width: calc(100% - 40px);
  margin: 34px auto 76px;
  overflow: hidden;
  background: var(--panel);
  border: 1px solid #b8c0c5;
  box-shadow: 0 20px 60px rgba(23, 33, 43, .08);
}

.masthead {
  padding: 36px 50px 32px;
  color: var(--ink);
  background: var(--panel);
  border-bottom: 1px solid var(--rule);
}

.site-kicker {
  margin: 0 0 11px;
  color: var(--accent);
  font: 600 .68rem/1.3 var(--sans);
  letter-spacing: .13em;
  text-transform: uppercase;
}

.site-title {
  margin: 0;
  font: 500 clamp(2.35rem, 6vw, 4.6rem)/.95 var(--serif);
  letter-spacing: -.05em;
}

.site-title a, .site-title a:visited {
  color: var(--ink);
  text-decoration: none;
}

.site-title a:hover { color: var(--accent); }

.masthead .tagline {
  max-width: 680px;
  margin: 16px 0 0;
  color: var(--muted);
  font: 400 1rem/1.55 var(--serif);
}

.masthead a, .masthead a:visited { color: inherit; border: 0; }

.nav {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 5px 21px;
  padding: 12px 50px;
  background: #eef1f1;
  border-bottom: 1px solid var(--rule);
  font-size: 14px;
}

.nav a, .nav a:visited {
  margin: 0;
  padding: 4px 0;
  color: var(--muted);
  border: 0;
  font: 500 .66rem/1.25 var(--sans);
  letter-spacing: .055em;
  text-decoration: none;
  text-transform: uppercase;
}

.nav a:hover { color: var(--accent); background: transparent; }
.nav a.current { color: var(--ink); border-bottom: 1px solid var(--accent); }
.nav .github { float: none; margin-left: auto; color: var(--ink); }

.content {
  max-width: 860px;
  padding: 58px 64px 76px;
  background: var(--panel);
}

.content > h1:first-child {
  margin-top: 0;
  padding: 0 0 25px;
  color: var(--ink);
  border-bottom: 2px solid var(--ink);
  font: 500 clamp(2.2rem, 5vw, 3.7rem)/1 var(--serif);
  letter-spacing: -.04em;
}

.content h1,
.content h2,
.content h3,
.content h4,
.content h5,
.content h6 {
  color: var(--ink);
  font-family: var(--serif);
}

.content h2 {
  margin: 47px 0 15px;
  padding: 0 0 8px;
  border-bottom: 1px solid var(--rule);
  font-size: 1.75rem;
  line-height: 1.15;
  letter-spacing: -.025em;
}

.content h3 {
  margin: 33px 0 9px;
  color: var(--ink);
  font: 600 1.05rem/1.25 var(--sans);
  letter-spacing: -.01em;
}

.content h4 { color: var(--ink-soft); font-family: var(--sans); }
.content p { max-width: 730px; }
.content strong, .content b { color: var(--ink); }
.content em, .content i { color: var(--ink-soft); }

.content ul, .content ol { padding-left: 24px; }
.content li { padding-left: 3px; }

code {
  padding: 1px 4px;
  color: var(--code-ink);
  background: var(--code-bg);
  border: 0;
  border-radius: 2px;
  font-family: var(--mono);
  font-size: .85em;
}

pre {
  margin: 18px 0 24px;
  padding: 20px 22px;
  color: #edf1f3;
  background: #17212b;
  border: 0;
  border-top: 3px solid var(--accent);
  border-radius: 0;
  box-shadow: none;
  font: 400 .76rem/1.7 var(--mono);
}

pre code { color: inherit; background: transparent; }

blockquote {
  margin: 22px 0;
  padding: 4px 0 4px 22px;
  color: var(--ink-soft);
  background: transparent;
  border-left: 3px solid var(--accent);
  font-style: normal;
}

table {
  width: 100%;
  margin: 24px 0 30px;
  background: transparent;
  border: 0;
  border-top: 1.5px solid var(--ink);
  border-bottom: 1.5px solid var(--ink);
  font-variant-numeric: tabular-nums;
}

th, td {
  padding: 10px 9px;
  border-right: 0;
  border-bottom: 1px solid var(--rule);
  font-size: .82rem;
}

th {
  color: var(--muted);
  background: transparent;
  font: 500 .66rem/1.35 var(--sans);
  letter-spacing: .045em;
  text-transform: uppercase;
}

tr:last-child td { border-bottom: 0; }

.content img {
  padding: 0;
  background: transparent;
  border: 1px solid var(--rule);
  box-shadow: none;
}

hr { margin: 42px 0; border-top: 1px solid var(--rule); }

.footer {
  padding: 19px 50px 22px;
  color: var(--muted);
  background: #eef1f1;
  border-top: 1px solid var(--rule);
  font: 400 .68rem/1.5 var(--sans);
  text-align: left;
}

.footer a, .footer a:visited { color: var(--link); border: 0; }
.footer a:hover { color: var(--accent); }

@media (max-width: 760px) {
  body { font-size: 16px; }
  .page { max-width: calc(100% - 18px); margin: 9px auto 36px; box-shadow: none; }
  .masthead, .nav, .content, .footer { padding-left: 22px; padding-right: 22px; }
  .masthead { padding-top: 28px; padding-bottom: 25px; }
  .nav { gap: 4px 15px; }
  .nav .github { width: 100%; margin-left: 0; }
  .content { padding-top: 40px; padding-bottom: 54px; }
  .content > h1:first-child { font-size: 2.35rem; }
  .content h2 { font-size: 1.5rem; }
  table { display: block; overflow-x: auto; white-space: nowrap; }
  pre { font-size: .7rem; }
}
"""


TEMPLATE = """\
<!doctype html>
<!-- Generated by tools/build_html_docs.py; edit docs/*.md instead. -->
<html lang="en" dir="ltr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} — fast-kalman</title>
<meta name="description" content="fast-kalman — fixed-size C++23 Kalman filters with a nanobind Python binding.">
<link rel="icon" href="{root}favicon.ico" sizes="any">
<link rel="icon" type="image/png" href="{root}favicon-32.png" sizes="32x32">
<link rel="icon" type="image/png" href="{root}favicon-16.png" sizes="16x16">
<link rel="apple-touch-icon" href="{root}apple-touch-icon.png" sizes="180x180">
<link rel="manifest" href="{root}site.webmanifest">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&amp;family=IBM+Plex+Sans:wght@400;500;600&amp;family=Source+Serif+4:opsz,wght@8..60,400;8..60,500;8..60,600&amp;display=swap" rel="stylesheet">
<link rel="stylesheet" href="{root}style.css">
</head>
<body>
<div class="page">
<header class="masthead">
<p class="site-kicker">Project documentation</p>
<div class="site-title"><a href="{root}index.html">fast-kalman</a></div>
<p class="tagline">Fixed-size C++23 state estimation with a thin Python interface.</p>
</header>
<nav class="nav">
{nav}
<a class="github" href="https://github.com/bitaskald/fast-kalman" rel="noopener">Source</a>
</nav>
<main class="content">
{content}
</main>
<footer class="footer">
fast-kalman · by Bitaskáld ·
open source on <a href="https://github.com/bitaskald/fast-kalman">GitHub</a>
</footer>
</div>
</body>
</html>
"""


def md_link_to_html(text: str) -> str:
    """Rewrite Markdown links that point at *.md so they resolve in the html/ output.

    Three flavours:
        [label](other.md)            -> [label](other.html)
        [label](other.md#anchor)     -> [label](other.html#anchor)
        [label](index.md)            -> [label](docs.html)
        [label](../CHANGELOG.md)     -> kept as-is (escapes docs/, see below)
    """

    def replacer(match: re.Match) -> str:
        label = match.group(1)
        url = match.group(2)
        if url.startswith(("http://", "https://", "mailto:", "#")):
            return match.group(0)
        # Anything that escapes docs/ (../...) we leave as-is. The generator
        # doesn't copy CHANGELOG.md into html/ today; users who want it
        # rendered should add a docs/changelog.md stub that references it.
        if url.startswith("../"):
            return match.group(0)
        path, separator, fragment = url.partition("#")
        if path.endswith(".md"):
            path = output_name(path)
            url = path + (separator + fragment if separator else "")
        return f"[{label}]({url})"

    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", replacer, text)


def render_page(source_md: Path, source_text: str, nav_html_for_current: str, root_prefix: str) -> str:
    rewritten = md_link_to_html(source_text)
    body_html = markdown.markdown(
        rewritten,
        extensions=["fenced_code", "tables", "toc", "sane_lists", "attr_list"],
        output_format="html5",
    )
    title = next(
        (label for fname, label in NAV if fname == source_md.name),
        source_md.stem.replace("-", " ").title(),
    )
    return TEMPLATE.format(
        title=title,
        nav=nav_html_for_current,
        content=body_html,
        source_path=f"docs/{source_md.name}",
        root=root_prefix,
    )


def build_nav_html(current: str | None, root_prefix: str) -> str:
    items = []
    for fname, label in NAV:
        css = " class=\"current\"" if fname == current else ""
        html_name = output_name(fname)
        items.append(f'<a href="{root_prefix}{html_name}"{css}>{label}</a>')
    return "\n".join(items)


ROBOTS_TXT = """\
User-agent: *
Allow: /
"""


def write_llms_full(out_path: Path, llms_txt: Path | None, source_dir: Path) -> None:
    """Generate llms-full.txt: llms.txt index + full inlined content of every doc.

    The llmstxt.org spec defines llms-full.txt as the expanded form of
    llms.txt, suitable for agents that want the entire documentation corpus in
    a single fetch.
    """
    pieces: list[str] = []
    if llms_txt is not None and llms_txt.exists():
        pieces.append(llms_txt.read_text(encoding="utf-8").rstrip())
        pieces.append("")
        pieces.append("---")
        pieces.append("")
    pieces.append("# fast-kalman — full documentation")
    pieces.append("")
    pieces.append(
        "The remainder of this file inlines every doc page in `docs/` "
        "in nav order, separated by `---` rules."
    )
    pieces.append("")
    for fname, label in NAV:
        md = source_dir / fname
        if not md.exists():
            continue
        pieces.append("---")
        pieces.append("")
        pieces.append(f"## File: docs/{fname} — {label}")
        pieces.append("")
        pieces.append(md.read_text(encoding="utf-8").rstrip())
        pieces.append("")
    out_path.write_text("\n".join(pieces).rstrip() + "\n", encoding="utf-8")


# File-extension allowlist for "what's a generated artifact that I should
# clear out before re-rendering." Anything else under html/ is preserved
# across builds (easter-egg PNGs, manually-placed assets, etc.).
GENERATED_SUFFIXES = {".html", ".css"}
GENERATED_FILENAMES = {"llms.txt", "llms-full.txt", "robots.txt"}
LOCAL_REFERENCE_RE = re.compile(r'\b(?:href|src)="([^"]+)"')


def _clear_generated(out_dir: Path) -> None:
    for child in out_dir.iterdir():
        # html/index.html is the hand-built project landing page, not generated
        # documentation. Keep it across documentation rebuilds.
        if child.name == "index.html":
            continue
        if child.is_file() and (
            child.suffix.lower() in GENERATED_SUFFIXES
            or child.name in GENERATED_FILENAMES
        ):
            child.unlink()


def _validate_output(out_dir: Path, llms_txt: Path | None) -> None:
    """Fail the build when the committed Cloudflare deployment is incomplete."""
    required = {
        out_dir / "style.css",
        out_dir / "llms-full.txt",
        out_dir / "robots.txt",
        *(out_dir / output_name(fname) for fname, _ in NAV),
    }
    if llms_txt is not None and llms_txt.exists():
        required.add(out_dir / "llms.txt")

    homepage = out_dir / "index.html"
    if homepage.exists():
        for reference in LOCAL_REFERENCE_RE.findall(
            homepage.read_text(encoding="utf-8")
        ):
            parsed = urlsplit(reference)
            if parsed.scheme or parsed.netloc or not parsed.path:
                continue
            relative_path = unquote(parsed.path).lstrip("/")
            required.add(out_dir / relative_path)

    missing = sorted(path.relative_to(out_dir) for path in required if not path.exists())
    if missing:
        fail("incomplete output; missing: " + ", ".join(map(str, missing)))

    print(f"  verified {len(required)} deployment targets")


def build(source_dir: Path, out_dir: Path, llms_txt: Path | None) -> int:
    if not source_dir.is_dir():
        fail(f"source directory not found: {source_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Preserve user-managed assets (easter-egg PNGs etc.); only clear out
    # what we know we will re-generate this run.
    _clear_generated(out_dir)

    (out_dir / "style.css").write_text(STYLE, encoding="utf-8")

    md_files = sorted(source_dir.glob("*.md"))
    if not md_files:
        fail(f"no .md files found under {source_dir}")

    nav_cache: dict[str, str] = {
        "__default__": build_nav_html(current=None, root_prefix=""),
    }
    for fname, _ in NAV:
        nav_cache[fname] = build_nav_html(current=fname, root_prefix="")

    for md in md_files:
        text = md.read_text(encoding="utf-8")
        nav_html = nav_cache.get(md.name, nav_cache["__default__"])
        html = render_page(md, text, nav_html, root_prefix="")
        out_path = out_dir / output_name(md.name)
        out_path.write_text(html, encoding="utf-8")
        print(f"  wrote {out_path.relative_to(REPO_ROOT)}")

    for child in source_dir.iterdir():
        if child.is_dir():
            dst = out_dir / child.name
            shutil.copytree(child, dst, dirs_exist_ok=True)
            print(f"  copied tree {child.name}/")
        elif child.suffix.lower() in (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"):
            shutil.copy2(child, out_dir / child.name)
            print(f"  copied asset {child.name}")

    if llms_txt is not None and llms_txt.exists():
        shutil.copy2(llms_txt, out_dir / "llms.txt")
        print(f"  copied llms.txt")

    write_llms_full(out_dir / "llms-full.txt", llms_txt, source_dir)
    print(f"  wrote llms-full.txt")

    (out_dir / "robots.txt").write_text(ROBOTS_TXT, encoding="utf-8")
    print(f"  wrote robots.txt")

    _validate_output(out_dir, llms_txt)

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build fast-kalman HTML docs.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                        help=f"source directory (default: {DEFAULT_SOURCE})")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help=f"output directory (default: {DEFAULT_OUT})")
    parser.add_argument("--llms-txt", type=Path, default=REPO_ROOT / "llms.txt",
                        help="path to llms.txt to copy into the output root")
    args = parser.parse_args()

    print(f"build_html_docs.py: rendering {args.source} -> {args.out}")
    rc = build(args.source, args.out, args.llms_txt)
    if rc == 0:
        print(f"build_html_docs.py: done. Serve with: python3 -m http.server -d {args.out}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
