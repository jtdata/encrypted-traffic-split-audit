"""Command line entry point.

Datasets are fetched, never committed. ``fetch`` downloads into data/raw and
stops; ``prepare`` builds the cached tables every notebook reads.
"""

from __future__ import annotations

import argparse
import logging
import sys

from etaudit.config import PATHS


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(prog="etaudit")
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch", help="download a dataset into data/raw")
    fetch.add_argument("dataset", choices=["vnat"])
    sub.add_parser("prepare", help="build the window and analysis tables (needs ~6 GB RAM)")
    args = parser.parse_args(argv)
    PATHS.ensure()

    if args.command == "fetch":
        from etaudit.io import fetch_vnat

        for path in fetch_vnat():
            logging.info("ready: %s", path.relative_to(PATHS.root))
    elif args.command == "prepare":
        from etaudit.prepare import (
            ANALYSIS_PARQUET,
            SEQUENCES_NPZ,
            build_analysis_table,
            build_sequences,
        )

        table = build_analysis_table()
        logging.info(
            "%d linked windows -> %s", len(table), ANALYSIS_PARQUET.relative_to(PATHS.root)
        )
        sequences = build_sequences()
        logging.info(
            "%d packet sequences -> %s", len(sequences), SEQUENCES_NPZ.relative_to(PATHS.root)
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
