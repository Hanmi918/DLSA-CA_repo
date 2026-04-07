"""
CLI for building a composite feature ranking inside the fully native repo.

Why this file exists
--------------------
The Stage 1 model families can each emit their own feature-importance ranking.
For the sensitivity experiments discussed earlier, we also need a repo-native
way to combine those per-model rankings into one composite order.

The old project already had a helper script for this task. Re-introducing it
here matters for two reasons:

1. portability:
   the new repo should not depend on utility scripts that live elsewhere;
2. experiment continuity:
   the user should be able to keep running the ranking/composite/sensitivity
   workflow entirely from ``DLSA_repo``.

The implementation deliberately stays thin: all ranking logic lives in
``dlsa_repo.stage1.feature_ranking`` so that the same functionality remains
available from both Python code and the CLI.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import pandas as pd

from dlsa_repo.shared.paths import make_repo_relative, resolve_from_repo
from dlsa_repo.stage1.feature_ranking import save_composite_rank_outputs


def _parse_rank_table_items(items: list[str]) -> Dict[str, Path]:
    """
    Parse repeated ``MODEL=PATH`` items into a mapping.

    The explicit ``MODEL=PATH`` syntax keeps the CLI unambiguous when more than
    two ranking tables are combined. We validate eagerly here so the user gets
    an immediate, readable error before any file I/O or plotting begins.
    """

    rank_tables: Dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(
                f"Invalid --rank-table value '{item}'. Expected format MODEL=PATH."
            )

        model_name, path = item.split("=", 1)
        model_name = model_name.strip()
        path = path.strip()
        if not model_name or not path:
            raise ValueError(
                f"Invalid --rank-table value '{item}'. Expected format MODEL=PATH."
            )

        # Paths are resolved relative to repo root so the CLI behaves the same
        # no matter where it is invoked from.
        rank_tables[model_name] = resolve_from_repo(path)

    if len(rank_tables) < 2:
        raise ValueError("At least two --rank-table entries are required.")
    return rank_tables


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the argument parser for the composite-ranking CLI."""

    parser = argparse.ArgumentParser(
        description="Build a composite feature ranking from per-model rank CSV files."
    )
    parser.add_argument(
        "--rank-table",
        action="append",
        required=True,
        help="Model rank table in the form MODEL=PATH. Repeat for multiple models.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where the composite CSV and optional plots should be written.",
    )
    parser.add_argument(
        "--artifact-stem",
        default="composite_rank",
        help="Base filename (without extension) for the composite outputs.",
    )
    parser.add_argument(
        "--no-png",
        action="store_true",
        help="Disable PNG composite plot output.",
    )
    parser.add_argument(
        "--no-pdf",
        action="store_true",
        help="Disable PDF composite plot output.",
    )
    return parser


def main() -> None:
    """Entry point used when the script is executed from the command line."""

    args = build_arg_parser().parse_args()
    rank_table_paths = _parse_rank_table_items(args.rank_table)

    # Read every ranking table into memory before calling the library helper.
    # The helper expects DataFrames so that it can remain independent of CLI
    # concerns such as path resolution and command-line validation.
    rank_tables = {
        model_name: pd.read_csv(path)
        for model_name, path in rank_table_paths.items()
    }

    output_dir = resolve_from_repo(args.output_dir)
    artifacts = save_composite_rank_outputs(
        output_dir=str(output_dir),
        artifact_stem=args.artifact_stem,
        rank_tables=rank_tables,
        save_png=not args.no_png,
        save_pdf=not args.no_pdf,
    )

    print("Composite rank saved:")
    print(f"  csv: {make_repo_relative(Path(artifacts['composite_path']))}")
    if not args.no_png:
        print(f"  png: {make_repo_relative(Path(artifacts['plot_path_base'] + '.png'))}")
    if not args.no_pdf:
        print(f"  pdf: {make_repo_relative(Path(artifacts['plot_path_base'] + '.pdf'))}")


if __name__ == "__main__":
    main()
