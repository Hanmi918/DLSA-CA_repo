"""
CLI entry point for Stage 1.

The CLI is intentionally thin. All real work lives in ``dlsa_repo.stage1`` so
that the same runner can be called programmatically or from scripts.
"""

from __future__ import annotations

import argparse
import json
import logging

from dlsa_repo.shared.config import load_config
from dlsa_repo.shared.logging_utils import configure_logging
from dlsa_repo.stage1.runner import run_stage1


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Stage 1 and create a standardised artifact bundle.")
    parser.add_argument("--config", "-c", required=True, help="Path to a Stage 1 YAML config.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    raw_config = load_config(args.config, expected_kind="stage1")
    debug = bool(raw_config.get("stage1", {}).get("model", {}).get("debug", False))
    configure_logging(debug=debug)
    logging.info("Starting Stage 1 with config: %s", raw_config.get("_config_path", args.config))
    logging.info(
        "Stage 1 target family=%s run_name=%s",
        raw_config["stage1"]["model"]["family"],
        raw_config["stage1"]["model"]["run_name"],
    )
    bundle = run_stage1(args.config)
    logging.info("Stage 1 complete. Artifact bundle written to: %s", bundle.artifact_dir)
    logging.info("Stage 1 metadata path: %s", bundle.metadata_path)
    logging.info("Stage 1 summary path: %s", bundle.artifact_dir / "repo_stage1_summary.json")
    print(
        json.dumps(
            {
                "artifact_dir": str(bundle.artifact_dir),
                "metadata_path": str(bundle.metadata_path),
                "summary_path": str(bundle.artifact_dir / "repo_stage1_summary.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
