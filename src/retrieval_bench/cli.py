"""Command-line entry point (stub until the runner exists in M3)."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args[:1] == ["eval"]:
        print("eval is not implemented yet (arrives in Milestone 3).")
        return 1
    print("usage: retrieval-bench eval")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
