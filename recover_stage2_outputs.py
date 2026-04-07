"""CLI entry point for recovering Stage 2 summaries from saved checkpoints."""

from __future__ import annotations

import argparse
import json
import logging

from dlsa_repo.shared.config import load_config
from dlsa_repo.shared.logging_utils import configure_logging
from dlsa_repo.stage2.runner import recover_stage2_from_checkpoints


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Recover missing Stage 2 summary outputs from an already completed native run "
            "by reusing the saved rolling checkpoints."
        )
    )
    parser.add_argument("--config", "-c", required=True, help="Path to a Stage 2 YAML config.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    raw_config = load_config(args.config, expected_kind="stage2")
    debug = bool(raw_config.get("stage2", {}).get("runtime", {}).get("debug", False))
    configure_logging(debug=debug)
    logging.info("Recovering Stage 2 outputs from config: %s", raw_config.get("_config_path", args.config))
    stats = recover_stage2_from_checkpoints(args.config)
    summary = {
        "sharpe": float(stats["sharpe"]),
        "ret": float(stats["ret"]),
        "std": float(stats["std"]),
    }
    logging.info("Stage 2 recovery complete. Summary: %s", summary)
    logging.info("Recovered Stage 2 summary CSV: %s", stats.get("summary_csv_path"))
    print(
        json.dumps(
            {
                "summary": summary,
                "output_dir": stats.get("output_dir"),
                "summary_csv_path": stats.get("summary_csv_path"),
                "summary_json_path": stats.get("summary_json_path"),
                "timeseries_path": stats.get("timeseries_path"),
                "progress_path": stats.get("progress_path"),
                "status_path": stats.get("status_path"),
                "effective_test_start_date": stats.get("effective_test_start_date"),
                "effective_test_end_date": stats.get("effective_test_end_date"),
                "keys": sorted(stats.keys()),
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
