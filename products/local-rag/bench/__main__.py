"""Command line for the benchmark data. Run from products/local-rag.

    python -m bench list                         # datasets, gold type, splits, licenses, pinned download size
    python -m bench fetch --raw DIR [NAME ...]   # download and check the pinned files (all sources by default)
    python -m bench convert --raw DIR --out DIR [DATASET ...]   # common format, split, SHA256SUMS (all converters)

NAME is a dataset name (all of its sources) or a source name from registry.SOURCES.
"""
import argparse
import importlib
import sys
import urllib.error

from . import fetch
from .registry import DATASETS, SOURCES

CONVERTERS = {"multihoprag": "bench.multihoprag"}  # dataset -> module with convert(raw, out)


def source_names(names):
    """Source names for dataset or source names, in order, without repeats."""
    out = []
    for name in names:
        if name in DATASETS:
            out += DATASETS[name].sources
        elif name in SOURCES:
            out.append(name)
        else:
            raise SystemExit(f"Unknown dataset or source: {name}. See python -m bench list.")
    return list(dict.fromkeys(out))


def pinned_bytes(names):
    return sum(f.size for n in names for f in SOURCES[n].files)


def cmd_list(args):
    for d in DATASETS.values():
        size = pinned_bytes(d.sources) / 1e9
        print(f"{d.name:<18} {d.kind:<6} {d.domain:<8} {'/'.join(d.splits):<9} {size:7.2f} GB  {d.license}")
    print(f"{len(DATASETS)} datasets from {len(SOURCES)} sources, {pinned_bytes(SOURCES) / 1e9:.2f} GB pinned")


def cmd_fetch(args):
    names = source_names(args.names) if args.names else list(SOURCES)
    print(f"Fetching {len(names)} source(s), {pinned_bytes(names) / 1e9:.2f} GB, into {args.raw}", flush=True)
    failed = []
    for name in names:  # one failed source does not stop the others; the exit status reports it
        try:
            fetch.fetch_source(name, args.raw)
        except (fetch.ChecksumError, urllib.error.URLError, OSError) as error:
            print(f"{name}: FAILED: {error}", file=sys.stderr, flush=True)
            failed.append(name)
    if failed:
        raise SystemExit(f"{len(failed)} of {len(names)} source(s) failed: {', '.join(failed)}")
    print(f"All {len(names)} source(s) present and checked.")


def cmd_convert(args):
    names = args.names or list(CONVERTERS)
    missing = [n for n in names if n not in CONVERTERS]
    if missing:
        raise SystemExit(f"No converter yet for: {', '.join(missing)}. Available: {', '.join(CONVERTERS)}.")
    for name in names:
        r = importlib.import_module(CONVERTERS[name]).convert(args.raw, args.out)
        q = r["split"]["questions"]
        print(f"{name}: {r['questions_out']} of {r['questions_in']} questions kept (drop rate {r['drop_rate']:.2%}); "
              f"dev {q['dev']}, test {q['test']}; dropped {r['dropped'] or 'none'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m bench", description="Local RAG benchmark data.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="datasets, splits, licenses and pinned sizes").set_defaults(run=cmd_list)
    f = sub.add_parser("fetch", help="download and check the pinned source files")
    f.add_argument("--raw", required=True, help="folder for the downloaded files (raw/<source>/...)")
    f.add_argument("names", nargs="*", help="datasets or sources (default: all sources)")
    f.set_defaults(run=cmd_fetch)
    c = sub.add_parser("convert", help="convert fetched sources to the common format and split them")
    c.add_argument("--raw", required=True, help="folder given to fetch")
    c.add_argument("--out", required=True, help="folder for converted datasets (<out>/<dataset>/...)")
    c.add_argument("names", nargs="*", help=f"datasets (default: all with a converter: {', '.join(CONVERTERS)})")
    c.set_defaults(run=cmd_convert)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
