"""Check your SERPs: ``python -m serp_poison page.json [more.json ...]``.

Exit status: 0 every page clean, 1 at least one page poisoned, 2 no page could be judged (not a
city-targeted search, or unreadable), 3 bad arguments.
"""

import argparse
import json
import sys

from . import MODEL_VERSION, check, formats


def _line(path, v):
    head = f"{path}: \"{v['query']}\" from {v['location'] or 'no city location'} ({v['device']}, " \
           f"{v['organic_results']} organic results)"
    if not v["applies"]:
        return head + "\n  not judged: v2 scores only page 1-2 web searches targeted at a city or region"
    word = "POISONED" if v["poisoned"] else "clean"
    return head + f"\n  {word}  score {v['score']:.4f}  (threshold {v['threshold']:.2f} for {v['device']})"


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m serp_poison",
        description=f"SERP poisoning detector {MODEL_VERSION}: judge Google results pages from a SERP provider's JSON.",
    )
    ap.add_argument("files", nargs="+", help="JSON files, one results page each ('-' reads standard input)")
    ap.add_argument("--format", default="auto", choices=("auto",) + formats.FORMATS,
                    help="provider format (default: detect it)")
    ap.add_argument("--location", help='the location searched, e.g. "Austin,Texas,United States", when the '
                    "response names it only by a numeric code")
    ap.add_argument("--json", action="store_true", help="print one JSON verdict per line")
    try:
        args = ap.parse_args(argv)
    except SystemExit as e:
        return 3 if e.code else 0
    judged = poisoned = 0
    for path in args.files:
        try:
            if path == "-":
                data = json.load(sys.stdin)
            else:
                with open(path, encoding="utf-8") as fh:
                    data = json.load(fh)
            v = check(data, args.format, args.location)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as e:
            print(f"{path}: could not read: {e}", file=sys.stderr)
            continue
        if v["applies"]:
            judged += 1
            poisoned += bool(v["poisoned"])
        print(json.dumps(dict(v, file=path)) if args.json else _line(path, v))
    if poisoned:
        return 1
    return 0 if judged else 2


if __name__ == "__main__":
    sys.exit(main())
