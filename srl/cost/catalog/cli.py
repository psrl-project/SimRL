"""Command line interface to build, inspect and query a frozen execution catalog."""

import argparse
import json
from pathlib import Path

from srl.cost.graph.evidence import read
from srl.cost.training.base import TrainingWorkload

from . import GraphCatalog


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    publish = commands.add_parser("publish")
    publish.add_argument("root", type=Path)
    publish.add_argument("sources", type=Path)
    for command in ("preload", "search"):
        sub = commands.add_parser(command)
        sub.add_argument("root", type=Path)
        sub.add_argument("--version")
        if command == "search":
            sub.add_argument("query", type=Path)
        else:
            sub.add_argument("--names", nargs="+")
    args = parser.parse_args(argv)
    if args.command == "publish":
        folder = args.sources.parent
        sources = {
            name: [folder / path for path in paths] if isinstance(paths, list) else folder / paths
            for name, paths in read(args.sources).items()
        }
        report = GraphCatalog.publish(args.root, sources).preload()
    else:
        catalog = GraphCatalog(args.root, args.version)
        if args.command == "preload":
            report = catalog.preload(args.names)
        else:
            query = read(args.query)
            workload = query["workload"]
            if isinstance(workload, dict):
                query["workload"] = TrainingWorkload(**workload)
            report = catalog.search(**query)
    print(json.dumps(report, sort_keys=True, indent=2))
