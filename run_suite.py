"""
CLI entry point for running a curated suite of experiments.

This script exists for one practical reason: for the report / submission
version of the repository, we want one clean "mainline batch" entry point
instead of dozens of hand-written one-off experiment configs.

The suite config defines:

- which family/K combinations to run,
- which Stage 1 / Stage 2 templates to start from,
- whether to keep or delete large intermediate Stage 1 raw outputs.

The numerical work still goes through the same native Stage 1 / Stage 2
pipelines as the rest of the repo. This script only handles orchestration.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from dlsa_repo.shared.config import deep_merge, dump_yaml, load_config
from dlsa_repo.shared.logging_utils import configure_logging
from dlsa_repo.shared.paths import resolve_from_config, resolve_from_repo
from dlsa_repo.stage1.runner import run_stage1
from dlsa_repo.stage2.runner import run_stage2


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a curated batch of Stage 1 + Stage 2 experiments."
    )
    parser.add_argument(
        "--config",
        "-c",
        required=True,
        help="Path to a suite YAML config.",
    )
    return parser


def _strip_internal_keys(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Drop loader-only bookkeeping keys before writing temporary configs."""

    cleaned = deepcopy(payload)
    cleaned.pop("_config_path", None)
    return cleaned


def _load_template(
    suite_config_path: str,
    template_path: str,
    *,
    expected_kind: str,
) -> Dict[str, Any]:
    resolved = resolve_from_config(template_path, suite_config_path)
    return _strip_internal_keys(load_config(resolved, expected_kind=expected_kind))


def _family_details(family: str, k: int) -> Dict[str, str | int]:
    family_lower = family.lower()
    if family_lower == "ipca":
        return {
            "family": "ipca",
            "stage1_run_name": f"ipca_w120_k{k}",
            "stage2_run_name": f"ipca_w120_k{k}_cnn_transformer",
            "results_tag": f"i120k{k}",
        }
    if family_lower in {"ca1", "ca2", "ca3"}:
        level = int(family_lower[-1])
        return {
            "family": "ca",
            "ca_level": level,
            "preset": f"paper_ca{level}",
            "artifact_tag": f"ca{level}",
            "stage1_run_name": f"ca{level}_expanding_k{k}_legacy_chars_filter",
            "stage2_run_name": f"ca{level}_expanding_k{k}_cnn_transformer_legacy_chars_filter",
            "results_tag": f"c{level}expv144k{k}_legacy_chars_filter",
        }
    raise ValueError(
        "suite experiment family must be one of 'ipca', 'ca1', 'ca2', or 'ca3'"
    )


def _compose_stage1_config(
    base_payload: Dict[str, Any],
    *,
    family: str,
    k: int,
) -> Tuple[Dict[str, Any], str]:
    details = _family_details(family, k)
    if details["family"] == "ipca":
        override = {
            "stage1": {
                "model": {
                    "family": "ipca",
                    "run_name": details["stage1_run_name"],
                    "num_factors": int(k),
                }
            }
        }
    else:
        override = {
            "stage1": {
                "model": {
                    "family": "ca",
                    "run_name": details["stage1_run_name"],
                    "num_factors": int(k),
                    "options": {
                        "preset": details["preset"],
                        "ca_level": int(details["ca_level"]),
                        "artifact_tag": details["artifact_tag"],
                    },
                }
            }
        }
    return deep_merge(base_payload, override), str(details["stage1_run_name"])


def _compose_stage2_config(
    base_payload: Dict[str, Any],
    *,
    family: str,
    k: int,
    artifact_path: str,
) -> Tuple[Dict[str, Any], str]:
    details = _family_details(family, k)
    override = {
        "stage2": {
            "runtime": {
                "run_name": details["stage2_run_name"],
                "results_tag": details["results_tag"],
            },
            "artifact": {
                "artifact_path": artifact_path,
            },
        }
    }
    return deep_merge(base_payload, override), str(details["stage2_run_name"])


def _write_suite_summary(
    output_dir: Path,
    rows: Iterable[Dict[str, Any]],
) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    csv_path = output_dir / "suite_summary.csv"
    json_path = output_dir / "suite_summary.json"

    fieldnames = [
        "family",
        "k",
        "stage1_run_name",
        "stage2_run_name",
        "sharpe",
        "ret",
        "std",
        "stage1_artifact_dir",
        "stage2_output_dir",
        "stage2_summary_csv_path",
        "stage2_summary_json_path",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump({"rows": rows}, handle, indent=2, ensure_ascii=False)

    return csv_path, json_path


def main() -> None:
    args = build_arg_parser().parse_args()
    suite_config = load_config(args.config, expected_kind="suite")
    configure_logging(debug=False)

    suite = suite_config["suite"]
    suite_name = str(suite.get("name", "suite")).strip() or "suite"
    continue_on_error = bool(suite.get("continue_on_error", False))
    auto_delete_stage1_native = bool(suite.get("auto_delete_stage1_native", False))

    logging.info(
        "Starting suite '%s' from config: %s",
        suite_name,
        suite_config.get("_config_path", args.config),
    )

    suite_output_dir = resolve_from_repo("runs") / "suite_runs" / suite_name
    composed_dir = suite_output_dir / "composed_configs"
    composed_dir.mkdir(parents=True, exist_ok=True)

    stage1_templates = suite.get("stage1_templates", {})
    if not isinstance(stage1_templates, dict):
        raise ValueError("suite.stage1_templates must be a mapping.")

    stage1_ipca_template = _load_template(
        suite_config["_config_path"],
        stage1_templates["ipca"],
        expected_kind="stage1",
    )
    stage1_ca_template = _load_template(
        suite_config["_config_path"],
        stage1_templates["ca"],
        expected_kind="stage1",
    )
    stage2_template = _load_template(
        suite_config["_config_path"],
        suite["stage2_template"],
        expected_kind="stage2",
    )

    rows: List[Dict[str, Any]] = []
    for idx, item in enumerate(suite.get("experiments", []), start=1):
        family = str(item["family"]).lower()
        k = int(item["k"])
        logging.info(
            "Suite experiment %s/%s: family=%s, K=%s",
            idx,
            len(suite.get("experiments", [])),
            family,
            k,
        )

        try:
            stage1_base = stage1_ipca_template if family == "ipca" else stage1_ca_template
            composed_stage1, stage1_run_name = _compose_stage1_config(
                stage1_base,
                family=family,
                k=k,
            )
            stage1_config_path = composed_dir / f"{stage1_run_name}_stage1.yaml"
            dump_yaml(stage1_config_path, composed_stage1)

            bundle = run_stage1(stage1_config_path)

            composed_stage2, stage2_run_name = _compose_stage2_config(
                stage2_template,
                family=family,
                k=k,
                artifact_path=str(bundle.artifact_dir),
            )
            stage2_config_path = composed_dir / f"{stage2_run_name}_stage2.yaml"
            dump_yaml(stage2_config_path, composed_stage2)

            stage2_stats = run_stage2(stage2_config_path)
            rows.append(
                {
                    "family": family,
                    "k": k,
                    "stage1_run_name": stage1_run_name,
                    "stage2_run_name": stage2_run_name,
                    "sharpe": float(stage2_stats["sharpe"]),
                    "ret": float(stage2_stats["ret"]),
                    "std": float(stage2_stats["std"]),
                    "stage1_artifact_dir": str(bundle.artifact_dir),
                    "stage2_output_dir": stage2_stats.get("output_dir"),
                    "stage2_summary_csv_path": stage2_stats.get("summary_csv_path"),
                    "stage2_summary_json_path": stage2_stats.get("summary_json_path"),
                }
            )

            if auto_delete_stage1_native:
                native_dir = resolve_from_repo("runs") / "stage1" / stage1_run_name / "native_stage1"
                if native_dir.exists():
                    logging.info(
                        "Deleting large Stage 1 native intermediate directory after Stage 2: %s",
                        native_dir,
                    )
                    shutil.rmtree(native_dir)

        except Exception:
            logging.exception("Suite experiment failed: family=%s, K=%s", family, k)
            if not continue_on_error:
                raise

    csv_path, json_path = _write_suite_summary(suite_output_dir, rows)
    logging.info("Suite summary CSV written to: %s", csv_path)
    logging.info("Suite summary JSON written to: %s", json_path)
    print(
        json.dumps(
            {
                "suite_name": suite_name,
                "suite_summary_csv": str(csv_path),
                "suite_summary_json": str(json_path),
                "num_completed_experiments": len(rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
