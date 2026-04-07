"""
CLI entry point for composed experiments.

An experiment config is the orchestration layer that stitches together Stage 1
and Stage 2 configs. This reflects the design decision agreed during planning:

- Stage 1 schema should stand on its own,
- Stage 2 schema should stand on its own,
- the composition layer decides how they are paired in one experiment run.
"""

from __future__ import annotations

import argparse
import json
import logging

from dlsa_repo.shared.config import dump_yaml, load_config
from dlsa_repo.shared.logging_utils import configure_logging
from dlsa_repo.shared.paths import resolve_from_config, resolve_from_repo
from dlsa_repo.stage1.runner import run_stage1
from dlsa_repo.stage2.runner import run_stage2


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a composed Stage 1 + Stage 2 experiment.")
    parser.add_argument("--config", "-c", required=True, help="Path to an experiment YAML config.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    experiment_config = load_config(args.config, expected_kind="experiment")
    experiment = experiment_config.get("experiment", {})
    configure_logging(debug=False)
    logging.info(
        "Starting composed experiment '%s' from config: %s",
        experiment.get("name", "experiment"),
        experiment_config.get("_config_path", args.config),
    )

    stage1_config_path = resolve_from_config(experiment["stage1_config"], experiment_config["_config_path"])
    stage2_config_path = resolve_from_config(experiment["stage2_config"], experiment_config["_config_path"])
    auto_run_stage1 = bool(experiment.get("auto_run_stage1", True))

    if auto_run_stage1:
        logging.info("Experiment step 1/2: running Stage 1 from %s", stage1_config_path)
        bundle = run_stage1(stage1_config_path)
        artifact_path = bundle.artifact_dir
        logging.info("Experiment step 1/2 complete. Stage 1 artifact: %s", artifact_path)
    else:
        artifact_path = resolve_from_config(experiment["artifact_path"], experiment_config["_config_path"])
        logging.info("Experiment step 1/2 skipped. Using existing artifact: %s", artifact_path)

    raw_stage2 = load_config(stage2_config_path, expected_kind="stage2")
    raw_stage2["stage2"]["artifact"]["artifact_path"] = str(artifact_path)

    temp_stage2_config = resolve_from_repo("runs") / f"{experiment.get('name', 'experiment')}_composed_stage2.yaml"
    dump_yaml(temp_stage2_config, raw_stage2)
    logging.info("Experiment step 2/2: running Stage 2 from composed config %s", temp_stage2_config)
    stage2_stats = run_stage2(temp_stage2_config)
    logging.info("Composed experiment '%s' complete.", experiment.get("name", "experiment"))
    logging.info("Composed experiment Stage 2 summary CSV: %s", stage2_stats.get("summary_csv_path"))
    print(
        json.dumps(
            {
                "experiment_name": experiment.get("name", "experiment"),
                "artifact_dir": str(artifact_path),
                "stage2_output_dir": stage2_stats.get("output_dir"),
                "stage2_summary_csv_path": stage2_stats.get("summary_csv_path"),
                "stage2_summary_json_path": stage2_stats.get("summary_json_path"),
                "stage2_timeseries_path": stage2_stats.get("timeseries_path"),
                "stage2_status_path": stage2_stats.get("status_path"),
                "summary": {
                    "sharpe": float(stage2_stats["sharpe"]),
                    "ret": float(stage2_stats["ret"]),
                    "std": float(stage2_stats["std"]),
                },
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
