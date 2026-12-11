"""python -m ai_origins [word]   list every model, or those matching a word."""

import sys

from . import catalogue, find


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    rows = find(argv[0]) if argv else catalogue()
    for row in sorted(rows, key=lambda r: (r["year"], r["name"])):
        print(f"{row['year']}  {row['use']:<48} {row['person']:<28} {row['summary']}")
    print(f"{len(rows)} models")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
