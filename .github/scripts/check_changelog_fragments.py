#!/usr/bin/env python3
"""Checks changelog fragments against the rules in changelog.d/README.md.

towncrier renders whatever a fragment says, so a fragment that breaks the
changelog's style would only be noticed at release time. This checks, for each
fragment:

* it sits directly in ``changelog.d/`` and is named ``<name>.<type>.md`` or
  ``<name>.<type>.<n>.md`` with a known type and no whitespace;
* its text is one bullet of at most about 200 characters with its ``- ENH: ``
  prefix (it may be wrapped in the file; it is rewrapped when rendered);
* it doesn't repeat the bullet or the prefix, end with a period, cite a PR,
  issue or Jira ticket, or name an environment variable.

Usage:
  python .github/scripts/check_changelog_fragments.py            # all fragments
  python .github/scripts/check_changelog_fragments.py FILE ...   # just these
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FRAGMENT_DIR = "changelog.d"
# Same order and names as [[tool.towncrier.type]] in pyproject.toml.
TYPES = ("api", "enh", "bug", "perf", "sec", "build", "maint", "tst", "doc", "ci")
MAX_CHARS = 200
# Not fragments: the docs and the template. By path: a README.md anywhere else
# is a misplaced fragment.
IGNORED = {f"{FRAGMENT_DIR}/README.md", f"{FRAGMENT_DIR}/template.md.j2"}

NAME = re.compile(r"^[^./\s][^/\s]*?\.(?P<type>[a-z]+)(?:\.\d+)?\.md$")
PREFIX = re.compile(r"^(-\s|\*\s|(" + "|".join(t.upper() for t in TYPES) + r"):)")
REFERENCE = re.compile(
    r"(?<![\w&])#\d+\b|\bgh-\d+\b|\bSD-\d+\b|github\.com/.+/(pull|issues)/", re.I
)
ENV_VAR = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+){1,}\b")


def problems(path: Path) -> list[str]:
    rel = path.relative_to(ROOT).as_posix()
    parts = rel.split("/")
    if len(parts) != 2 or parts[0] != FRAGMENT_DIR:
        return [f"{rel}: fragments go directly in {FRAGMENT_DIR}/"]
    match = NAME.match(parts[1])
    if not match or match["type"] not in TYPES:
        return [
            f"{rel}: name it <name>.<type>.md, without spaces, with <type> one of "
            f"{', '.join(TYPES)}"
        ]
    prefix = f"- {match['type'].upper()}: "

    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return [f"{rel}: is empty"]
    found = []
    if any(PREFIX.match(line.strip()) for line in raw.splitlines()):
        found.append(
            f"{rel}: no bullet or type prefix; one fragment is one bullet, and "
            "its prefix comes from the file name"
        )
    if "\n\n" in raw:
        found.append(f"{rel}: one bullet is one paragraph")
    # The template joins the lines and rewraps them at 92 columns.
    text = " ".join(line.strip() for line in raw.splitlines() if line.strip())
    if len(prefix) + len(text) > MAX_CHARS:
        found.append(
            f"{rel}: {len(prefix) + len(text)} characters with '{prefix}'; "
            f"keep it to about {MAX_CHARS}"
        )
    if text.endswith("."):
        found.append(f"{rel}: no trailing period")
    if REFERENCE.search(text):
        found.append(f"{rel}: no PR, issue or Jira references")
    if ENV_VAR.search(text):
        found.append(f"{rel}: no environment variables; say what changed for the user")
    return found


def main(argv: list[str]) -> int:
    if argv:
        paths = [(ROOT / a).resolve() for a in argv]
    else:
        paths = sorted(p for p in (ROOT / FRAGMENT_DIR).rglob("*") if p.is_file())
    paths = [p for p in paths if p.relative_to(ROOT).as_posix() not in IGNORED]

    errors = [e for p in paths for e in problems(p)]
    for e in errors:
        print(e, file=sys.stderr)
    if errors:
        return 1
    print(f"{len(paths)} changelog fragment(s) valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
