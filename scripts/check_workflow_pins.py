#!/usr/bin/env python3
"""Verify every external GitHub Action in workflows and composite actions uses a 40-char SHA."""

from __future__ import annotations

import re
import sys
from pathlib import Path

USES_RE = re.compile(r"^\s*-?\s*uses:\s*([^\s#]+)")
SHA_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}$")


def main() -> int:
    root = Path(__file__).resolve().parents[1] / ".github"
    files = sorted((root / "workflows").glob("*.yml")) + sorted(
        (root / "actions").glob("*/action.yml")
    )
    if not files:
        print(f"No workflow or action files found under {root}", file=sys.stderr)
        return 1
    bad: list[str] = []
    for path in files:
        rel = path.relative_to(root.parent)
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            m = USES_RE.match(line)
            if not m:
                continue
            ref = m.group(1).strip("'\"")
            if ref.startswith("./"):
                continue
            if not SHA_RE.match(ref):
                bad.append(f"{rel}:{lineno}: {ref}")
    if bad:
        print("Unpinned GitHub Actions references found:", file=sys.stderr)
        for item in bad:
            print(f"  {item}", file=sys.stderr)
        return 1
    print(f"All external workflow/action refs pinned to 40-char SHAs across {len(files)} files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
