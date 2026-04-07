"""
Repo-native utilities for Stage 1 feature-count sensitivity experiments.

This file serves two closely related purposes:

1. ``generate``:
   create many Stage 1 configs that differ only in how many top-ranked
   features they keep;
2. ``summarize``:
   read the resulting Stage 1 artifact bundles and compute the residual-based
   diagnostics used in the sensitivity analysis.

The intent is to keep the workflow entirely inside ``DLSA_repo``:

- ranking tables are native,
- generated configs are native,
- artifact bundles are native,
- summary metrics are computed from the standard artifact contract.

That keeps the repo portable and avoids falling back to older path conventions.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import numpy as np
import pandas as pd

from dlsa_repo.shared.config import dump_yaml, load_config
from dlsa_repo.shared.paths import make_repo_relative, repo_root, resolve_from_repo
from dlsa_repo.stage1.artifacts import load_stage1_bundle


DEFAULT_COUNTS_JSON = repo_root() / "configs" / "base" / "feature_counts_46_to_20.json"


def _strip_loader_runtime_keys(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Remove loader-injected keys before writing a generated config back to disk.

    ``load_config`` adds bookkeeping fields such as ``_config_path`` so later
    code can resolve inherited paths. Generated configs should not persist those
    runtime-only values, otherwise the YAML becomes harder to read and may even
    become misleading after files are moved or copied.
    """

    cleaned = dict(payload)
    cleaned.pop("_config_path", None)
    return cleaned


def _ensure_counts(args: argparse.Namespace) -> List[int]:
    """
    Resolve the feature-count schedule requested by the user.

    The CLI supports two input styles:

    - explicit ``--counts 46,44,42,...`` for quick one-off experiments;
    - a JSON file for the default project schedule.
    """

    if args.counts:
        counts = [int(part.strip()) for part in args.counts.split(",") if part.strip()]
    else:
        counts_path = resolve_from_repo(args.counts_json or DEFAULT_COUNTS_JSON)
        with counts_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict):
            counts = [int(x) for x in payload.get("counts", [])]
        elif isinstance(payload, list):
            counts = [int(x) for x in payload]
        else:
            raise ValueError(f"Unsupported counts payload in '{counts_path}'.")

    if not counts:
        raise ValueError("Feature-count list must be non-empty.")
    counts = list(dict.fromkeys(counts))
    if any(k <= 0 for k in counts):
        raise ValueError("All feature counts must be >= 1.")
    return counts


def _default_tag(base_config_path: Path) -> str:
    """Use the base config stem as the default experiment tag."""

    return base_config_path.stem


def _configure_stage1_subset(
    base_cfg: Dict[str, Any],
    *,
    model_name: str,
    tag: str,
    keep_top_k: int,
    rank_file_rel: str,
) -> Dict[str, Any]:
    """
    Create one generated Stage 1 config for a ``top_k`` subset.

    The guiding idea is:

    - keep the base experiment as intact as possible,
    - only override the fields that genuinely change in the sensitivity sweep,
    - make the output layout deterministic and easy to inspect.
    """

    cfg = _strip_loader_runtime_keys(base_cfg)
    stage1 = cfg.setdefault("stage1", {})
    dataset = stage1.setdefault("dataset", {})
    model = stage1.setdefault("model", {})

    # Once the first base config has already produced the preprocessed `.npz`
    # files, the sensitivity sweep should reuse them. Reprocessing on every run
    # would be slower and would also make the generated configs harder to reason
    # about.
    dataset["preprocess_data"] = False

    # Organize outputs by tag/model/top_k so the artifact directories remain
    # easy to inspect manually.
    model["output_root"] = f"./runs/stage1_sensitivity/{tag}/{model_name}"
    model["run_name"] = f"top_{int(keep_top_k)}"

    # The sweep is about feature subset effects, not about re-running feature
    # analysis on every subset. Those ranking artifacts would only add clutter
    # and disk usage, so they are disabled here by design.
    model["feature_analysis"] = {"enabled": False}

    # The new repo stores feature-subset instructions in the Stage 1 config
    # itself. That means the generated config is self-contained: it carries both
    # the base experimental setup and the exact ranking-based subset rule.
    model["feature_subset"] = {
        "enabled": True,
        "mode": "top_k_from_rank",
        "rank_file": rank_file_rel,
        "keep_top_k": int(keep_top_k),
    }

    # Sensitivity experiments only compare Stage 1 residual quality, so we
    # explicitly disable comp-matrix emission to save time and space.
    model["emit_comp_mtx"] = False
    chunking = model.setdefault("chunking", {})
    if isinstance(chunking, dict):
        chunking["enabled"] = False

    return cfg


def _write_manifest_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write a CSV manifest so the generated sweep remains scriptable."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "tag",
        "keep_top_k",
        "base_config",
        "generated_config",
        "rank_file",
        "output_root",
        "run_name",
        "artifact_dir",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _write_manifest_json(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write the same manifest in JSON form for programmatic use."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(list(rows), handle, ensure_ascii=False, indent=2)


def _write_runner_ps1(path: Path, config_paths: Sequence[str]) -> None:
    """
    Write a simple sequential PowerShell runner for the generated configs.

    The script keeps the commands explicit rather than hiding them behind more
    meta-logic. That makes the generated runner easier to inspect and edit when
    the user wants to run only part of the sweep.
    """

    lines = [
        '$ErrorActionPreference = "Stop"',
        "",
        f'Set-Location "{repo_root()}"',
        "",
    ]
    for cfg_path in config_paths:
        lines.append(f"python run_stage1.py -c {cfg_path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_configs(args: argparse.Namespace) -> None:
    """Generate all Stage 1 configs and manifests for a sensitivity sweep."""

    base_config_path = resolve_from_repo(args.base_config)
    rank_file_path = resolve_from_repo(args.rank_file)
    base_cfg = load_config(base_config_path, expected_kind="stage1")

    model_name = str(base_cfg["stage1"]["model"]["family"]).lower()
    if model_name not in {"ipca", "ca"}:
        raise ValueError(
            "Stage 1 sensitivity generation currently supports only 'ipca' and 'ca'."
        )

    counts = _ensure_counts(args)
    tag = args.tag or _default_tag(base_config_path)

    config_dir = resolve_from_repo(
        args.output_config_dir
        or f"./results/stage1_sensitivity/{tag}/configs"
    )
    manifest_csv_path = resolve_from_repo(
        args.manifest_csv or config_dir / f"{tag}_manifest.csv"
    )
    manifest_json_path = resolve_from_repo(
        args.manifest_json or config_dir / f"{tag}_manifest.json"
    )
    runner_path = resolve_from_repo(
        args.runner or f"./results/stage1_sensitivity/{tag}/run_stage1_{tag}.ps1"
    )

    rank_file_rel = make_repo_relative(rank_file_path)
    base_config_rel = make_repo_relative(base_config_path)

    rows: List[Dict[str, Any]] = []
    config_relpaths: List[str] = []

    for keep_top_k in counts:
        cfg = _configure_stage1_subset(
            base_cfg,
            model_name=model_name,
            tag=tag,
            keep_top_k=keep_top_k,
            rank_file_rel=rank_file_rel,
        )

        config_name = f"{base_config_path.stem}-top{keep_top_k}-stage1.yaml"
        config_path = config_dir / config_name
        dump_yaml(config_path, cfg)

        generated_rel = make_repo_relative(config_path)
        config_relpaths.append(generated_rel)

        output_root = resolve_from_repo(cfg["stage1"]["model"]["output_root"])
        run_name = str(cfg["stage1"]["model"]["run_name"])
        artifact_dir = output_root / run_name / "artifact"

        rows.append(
            {
                "model": model_name,
                "tag": tag,
                "keep_top_k": int(keep_top_k),
                "base_config": base_config_rel,
                "generated_config": generated_rel,
                "rank_file": rank_file_rel,
                "output_root": make_repo_relative(output_root),
                "run_name": run_name,
                "artifact_dir": make_repo_relative(artifact_dir),
            }
        )

    _write_manifest_csv(manifest_csv_path, rows)
    _write_manifest_json(manifest_json_path, rows)
    _write_runner_ps1(runner_path, config_relpaths)

    print(f"Generated {len(rows)} stage-1 configs for '{model_name}'.")
    print(f"Manifest CSV: {make_repo_relative(manifest_csv_path)}")
    print(f"Manifest JSON: {make_repo_relative(manifest_json_path)}")
    print(f"Runner PS1: {make_repo_relative(runner_path)}")


def _load_manifest(path: Path) -> List[Dict[str, Any]]:
    """Load either a CSV or JSON manifest into a list of row dictionaries."""

    if path.suffix.lower() == ".json":
        # ``utf-8-sig`` intentionally accepts both plain UTF-8 and UTF-8 with
        # BOM. That makes the tool more robust when manifests are created on
        # Windows by editors or shells that silently add a BOM marker.
        with path.open("r", encoding="utf-8-sig") as handle:
            rows = json.load(handle)
        if not isinstance(rows, list):
            raise ValueError(f"Manifest JSON '{path}' must contain a list.")
        return [dict(row) for row in rows]

    rows_df = pd.read_csv(path)
    return rows_df.to_dict(orient="records")


def _compute_stage1_metrics(
    *,
    artifact_dir: Path,
) -> Dict[str, Any]:
    """
    Compute residual diagnostics from one Stage 1 artifact bundle.

    The new implementation uses the artifact contract directly instead of
    reconstructing family-specific filenames. That is exactly the point of the
    standardised bundle: tools like this should not need to care whether the
    residuals came from CA or IPCA.
    """

    bundle = load_stage1_bundle(artifact_dir)
    residuals = np.load(bundle.residuals_path, allow_pickle=True)
    idxs_selected = np.load(bundle.idxs_selected_all_path, allow_pickle=True).astype(bool)
    first_oos_info = np.load(bundle.first_oos_date_path, allow_pickle=True)
    daily_returns_path = resolve_from_repo(bundle.metadata["layer_a"]["daily_returns_path"])

    with np.load(daily_returns_path, allow_pickle=True) as payload:
        if "data" in payload:
            daily_returns = payload["data"]
        elif "daily_returns" in payload:
            daily_returns = payload["daily_returns"]
        else:
            raise ValueError(f"Could not find returns array in '{daily_returns_path}'.")

    if first_oos_info.ndim == 0:
        raise ValueError(f"Unexpected first-oos-date payload in '{bundle.first_oos_date_path}'.")

    first_oos_daily_idx = int(first_oos_info[0])
    first_oos_yyyymmdd = int(first_oos_info[1]) if first_oos_info.size > 1 else -1

    # Stage 1 residuals are always aligned to the OOS region starting at
    # ``first_oos_daily_idx``. We explicitly slice the daily returns here so the
    # metric definitions stay transparent.
    returns_slice = daily_returns[
        first_oos_daily_idx : first_oos_daily_idx + residuals.shape[0], :
    ]
    if returns_slice.shape != residuals.shape:
        raise ValueError(
            f"Residual shape {residuals.shape} does not match returns slice shape {returns_slice.shape} "
            f"for artifact '{artifact_dir}'."
        )
    if idxs_selected.shape != residuals.shape:
        raise ValueError(
            f"idxs_selected shape {idxs_selected.shape} does not match residual shape {residuals.shape} "
            f"for artifact '{artifact_dir}'."
        )

    valid_mask = idxs_selected & np.isfinite(returns_slice) & np.isfinite(residuals)
    if not np.any(valid_mask):
        raise ValueError(f"No valid observations found for artifact '{artifact_dir}'.")

    residual_vals = residuals[valid_mask].astype(np.float64, copy=False)
    return_vals = returns_slice[valid_mask].astype(np.float64, copy=False)
    abs_resid = np.abs(residual_vals)

    denom = float(np.sum(return_vals ** 2))
    if denom <= 0:
        raise ValueError(f"Non-positive return sum-of-squares for artifact '{artifact_dir}'.")

    return {
        "valid_obs": int(valid_mask.sum()),
        "first_oos_daily_idx": first_oos_daily_idx,
        "first_oos_date": first_oos_yyyymmdd,
        "abs_mean": float(np.mean(abs_resid)),
        "std": float(np.std(residual_vals)),
        "q95_abs": float(np.quantile(abs_resid, 0.95)),
        "oos_total_r2": float(1.0 - np.sum(residual_vals ** 2) / denom),
        "residual_num_days": int(residuals.shape[0]),
        "residual_num_assets": int(residuals.shape[1]),
    }


def summarize_results(args: argparse.Namespace) -> None:
    """Summarize one or more generated Stage 1 sensitivity manifests."""

    manifest_paths = [resolve_from_repo(p) for p in args.manifest]
    rows: List[Dict[str, Any]] = []

    for manifest_path in manifest_paths:
        manifest_rows = _load_manifest(manifest_path)
        for row in manifest_rows:
            artifact_dir = resolve_from_repo(str(row["artifact_dir"]))
            metrics = _compute_stage1_metrics(artifact_dir=artifact_dir)
            rows.append(
                {
                    "model": row["model"],
                    "tag": row["tag"],
                    "keep_top_k": int(row["keep_top_k"]),
                    "generated_config": row["generated_config"],
                    "artifact_dir": row["artifact_dir"],
                    **metrics,
                }
            )

    summary_df = pd.DataFrame(rows)
    if summary_df.empty:
        raise ValueError("No rows were summarized.")

    summary_df = summary_df.sort_values(
        by=["model", "keep_top_k"], ascending=[True, False]
    ).reset_index(drop=True)

    default_output = manifest_paths[0].with_name(manifest_paths[0].stem + "_summary.csv")
    output_csv = resolve_from_repo(args.output_csv or default_output)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(output_csv, index=False)

    print(f"Summary CSV: {make_repo_relative(output_csv)}")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser with subcommands."""

    parser = argparse.ArgumentParser(
        description="Generate and summarize native Stage 1 sensitivity experiments."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate_parser = subparsers.add_parser(
        "generate",
        help="Generate Stage 1 configs/manifests for a feature-count sensitivity sweep.",
    )
    generate_parser.add_argument("--base-config", required=True, help="Base Stage 1 config.")
    generate_parser.add_argument("--rank-file", required=True, help="Ranking CSV used for top-k selection.")
    generate_parser.add_argument("--tag", default="", help="Experiment tag for generated configs.")
    generate_parser.add_argument(
        "--counts",
        default="",
        help="Comma-separated feature counts, e.g. '46,44,42,40'.",
    )
    generate_parser.add_argument(
        "--counts-json",
        default="",
        help="Optional JSON file containing the default feature-count schedule.",
    )
    generate_parser.add_argument(
        "--output-config-dir",
        default="",
        help="Directory for generated Stage 1 configs.",
    )
    generate_parser.add_argument("--manifest-csv", default="", help="Optional CSV manifest path.")
    generate_parser.add_argument("--manifest-json", default="", help="Optional JSON manifest path.")
    generate_parser.add_argument("--runner", default="", help="Optional generated PowerShell runner path.")
    generate_parser.set_defaults(func=generate_configs)

    summarize_parser = subparsers.add_parser(
        "summarize",
        help="Summarize residual diagnostics from one or more sensitivity manifests.",
    )
    summarize_parser.add_argument(
        "--manifest",
        nargs="+",
        required=True,
        help="One or more manifest CSV/JSON files produced by the generate step.",
    )
    summarize_parser.add_argument(
        "--output-csv",
        default="",
        help="Optional output CSV path for the summary table.",
    )
    summarize_parser.set_defaults(func=summarize_results)

    return parser


def main() -> None:
    """CLI entry point."""

    parser = build_arg_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
