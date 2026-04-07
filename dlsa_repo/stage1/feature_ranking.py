import json
import logging
import os
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    # These utilities only write figures to disk. For portability we therefore
    # force a non-interactive backend before importing pyplot so headless
    # machines without Tcl/Tk can still generate ranking plots.
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - plotting is optional at runtime
    plt = None


def resolve_feature_names(
    monthly_variable: Optional[Sequence[Any]],
    returns_idx: int,
    num_characteristics: int,
) -> Sequence[str]:
    if monthly_variable is not None:
        monthly_variable = list(monthly_variable)
        if len(monthly_variable) > returns_idx:
            return [
                str(name)
                for idx, name in enumerate(monthly_variable)
                if idx != int(returns_idx)
            ]
    return [f"feature_{idx:02d}" for idx in range(int(num_characteristics))]


def resolve_feature_analysis_config(
    feature_analysis: Optional[Mapping[str, Any]],
    *,
    default_method: str,
    default_eval_split: str = "validation",
) -> Dict[str, Any]:
    cfg = dict(feature_analysis or {})
    enabled = bool(cfg.get("enabled", False))
    return {
        "enabled": enabled,
        "method": str(cfg.get("method", default_method)).lower(),
        "output_subdir": str(cfg.get("output_subdir", "feature_importance")).strip()
        or "feature_importance",
        "save_window_scores": bool(cfg.get("save_window_scores", True)),
        "save_rank_plot": bool(cfg.get("save_rank_plot", True)),
        "save_png": bool(cfg.get("save_png", True)),
        "save_pdf": bool(cfg.get("save_pdf", True)),
        "eval_split": str(cfg.get("eval_split", default_eval_split)).lower(),
        "validation_months": (
            None
            if cfg.get("validation_months", None) in (None, "")
            else int(cfg.get("validation_months"))
        ),
        "plot_title": str(cfg.get("plot_title", "")).strip(),
    }


def _read_rank_order(rank_file: str) -> Sequence[str]:
    rank_df = pd.read_csv(rank_file)
    if "feature_name" not in rank_df.columns:
        raise ValueError(
            f"Rank file '{rank_file}' must contain a 'feature_name' column"
        )
    for rank_col in ("rank", "average_rank", "composite_rank"):
        if rank_col in rank_df.columns:
            rank_df = rank_df.sort_values(rank_col, ascending=True)
            return rank_df["feature_name"].astype(str).tolist()
    for score_col in ("mean_score", "score"):
        if score_col in rank_df.columns:
            rank_df = rank_df.sort_values(score_col, ascending=False)
            return rank_df["feature_name"].astype(str).tolist()
    raise ValueError(
        f"Rank file '{rank_file}' must contain one of "
        f"'rank', 'average_rank', 'composite_rank', 'mean_score', or 'score'"
    )


def resolve_feature_subset(
    feature_names: Sequence[str],
    feature_subset: Optional[Mapping[str, Any]],
) -> Tuple[np.ndarray, Sequence[str], Dict[str, Any]]:
    feature_names = [str(name) for name in feature_names]
    default_indices = np.arange(len(feature_names), dtype=np.int64)
    default_meta = {
        "enabled": False,
        "mode": "all",
        "selected_feature_names": list(feature_names),
        "selected_feature_indices": default_indices.tolist(),
    }
    if not feature_subset or not bool(feature_subset.get("enabled", False)):
        return default_indices, feature_names, default_meta

    cfg = dict(feature_subset)
    mode = str(cfg.get("mode", "top_k_from_rank")).lower()
    if mode == "all":
        selected_feature_names = list(feature_names)
    elif mode == "top_k_from_rank":
        rank_file = str(cfg.get("rank_file", "")).strip()
        if not rank_file:
            raise ValueError("feature_subset.rank_file must be provided")
        keep_top_k = int(cfg.get("keep_top_k", len(feature_names)))
        if keep_top_k <= 0:
            raise ValueError("feature_subset.keep_top_k must be >= 1")
        ordered_names = _read_rank_order(rank_file)
        ordered_names = [name for name in ordered_names if name in feature_names]
        selected_feature_names = ordered_names[:keep_top_k]
    elif mode == "explicit_names":
        selected_feature_names = [str(name) for name in cfg.get("feature_names", [])]
        if len(selected_feature_names) == 0:
            raise ValueError(
                "feature_subset.feature_names must be non-empty for mode='explicit_names'"
            )
    elif mode == "explicit_indices":
        selected_indices = np.array(cfg.get("feature_indices", []), dtype=np.int64)
        if selected_indices.size == 0:
            raise ValueError(
                "feature_subset.feature_indices must be non-empty for mode='explicit_indices'"
            )
        if np.any(selected_indices < 0) or np.any(selected_indices >= len(feature_names)):
            raise ValueError("feature_subset.feature_indices contains out-of-range values")
        selected_feature_names = [feature_names[int(idx)] for idx in selected_indices]
    else:
        raise ValueError(
            "feature_subset.mode must be one of 'all', 'top_k_from_rank', "
            "'explicit_names', or 'explicit_indices'"
        )

    exclude_feature_names = [str(name) for name in cfg.get("exclude_feature_names", [])]
    exclude_feature_indices = np.array(
        cfg.get("exclude_feature_indices", []), dtype=np.int64
    )
    exclude_names_from_rank = []
    exclude_top_n_from_rank = int(cfg.get("exclude_top_n_from_rank", 0))
    exclude_rank_file = str(
        cfg.get("exclude_rank_file", cfg.get("rank_file", ""))
    ).strip()
    if exclude_top_n_from_rank < 0:
        raise ValueError("feature_subset.exclude_top_n_from_rank must be >= 0")
    if exclude_top_n_from_rank > 0:
        if not exclude_rank_file:
            raise ValueError(
                "feature_subset.exclude_top_n_from_rank requires "
                "feature_subset.exclude_rank_file or feature_subset.rank_file"
            )
        exclude_names_from_rank = _read_rank_order(exclude_rank_file)[
            :exclude_top_n_from_rank
        ]

    name_to_idx = {name: idx for idx, name in enumerate(feature_names)}
    missing_names = [name for name in selected_feature_names if name not in name_to_idx]
    if missing_names:
        raise ValueError(
            f"feature_subset requested unknown feature names: {missing_names[:5]}"
        )

    if exclude_feature_indices.size > 0:
        if np.any(exclude_feature_indices < 0) or np.any(
            exclude_feature_indices >= len(feature_names)
        ):
            raise ValueError(
                "feature_subset.exclude_feature_indices contains out-of-range values"
            )
        exclude_feature_names.extend(
            feature_names[int(idx)] for idx in exclude_feature_indices
        )
    if exclude_names_from_rank:
        exclude_feature_names.extend(str(name) for name in exclude_names_from_rank)

    exclude_missing_names = [
        name for name in exclude_feature_names if name not in name_to_idx
    ]
    if exclude_missing_names:
        raise ValueError(
            f"feature_subset requested unknown excluded feature names: "
            f"{exclude_missing_names[:5]}"
        )
    exclude_name_set = set(exclude_feature_names)

    deduped_names = []
    seen = set()
    for name in selected_feature_names:
        if name not in seen and name not in exclude_name_set:
            deduped_names.append(name)
            seen.add(name)
    if len(deduped_names) == 0:
        raise ValueError(
            "feature_subset exclusions removed all selected features; "
            "at least one feature must remain"
        )
    selected_indices = np.array([name_to_idx[name] for name in deduped_names], dtype=np.int64)
    subset_meta = {
        "enabled": True,
        "mode": mode,
        "selected_feature_names": list(deduped_names),
        "selected_feature_indices": selected_indices.tolist(),
        "excluded_feature_names": sorted(exclude_name_set),
        "excluded_feature_indices": sorted(
            {int(name_to_idx[name]) for name in exclude_name_set}
        ),
        "keep_top_k": (
            None if "keep_top_k" not in cfg else int(cfg.get("keep_top_k", len(deduped_names)))
        ),
        "rank_file": str(cfg.get("rank_file", "")).strip() or None,
        "exclude_rank_file": exclude_rank_file or None,
        "exclude_top_n_from_rank": exclude_top_n_from_rank,
    }
    return selected_indices, deduped_names, subset_meta


def summarize_importance_matrix(
    feature_names: Sequence[str],
    importance_matrix: np.ndarray,
) -> pd.DataFrame:
    feature_names = [str(name) for name in feature_names]
    importance_matrix = np.asarray(importance_matrix, dtype=np.float64)
    if importance_matrix.ndim != 2:
        raise ValueError("importance_matrix must be two-dimensional")
    if importance_matrix.shape[1] != len(feature_names):
        raise ValueError(
            "importance_matrix second dimension must match number of feature_names"
        )

    summary = pd.DataFrame(
        {
            "feature_name": feature_names,
            "mean_score": np.nanmean(importance_matrix, axis=0),
            "std_score": np.nanstd(importance_matrix, axis=0),
            "median_score": np.nanmedian(importance_matrix, axis=0),
            "min_score": np.nanmin(importance_matrix, axis=0),
            "max_score": np.nanmax(importance_matrix, axis=0),
            "non_nan_windows": np.sum(np.isfinite(importance_matrix), axis=0).astype(int),
        }
    )
    summary = summary.sort_values(
        by=["mean_score", "median_score", "feature_name"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    summary["rank"] = np.arange(1, len(summary) + 1, dtype=int)
    return summary


def save_rank_plot(
    summary_df: pd.DataFrame,
    plot_path_base: str,
    *,
    title: str,
    save_png: bool,
    save_pdf: bool,
) -> None:
    if plt is None:
        logging.warning("matplotlib is unavailable; skipping rank plot '%s'", plot_path_base)
        return

    plot_df = summary_df.copy().sort_values("rank", ascending=True)
    fig_height = max(6, 0.32 * len(plot_df) + 1.5)
    fig, ax = plt.subplots(figsize=(10, fig_height))
    ax.barh(
        plot_df["feature_name"],
        plot_df["mean_score"],
        color="#3E7CB1",
        edgecolor="white",
    )
    ax.invert_yaxis()
    ax.set_xlabel("Mean importance score")
    ax.set_ylabel("Feature")
    ax.set_title(title)
    fig.tight_layout()

    if save_png:
        fig.savefig(plot_path_base + ".png", dpi=200, bbox_inches="tight")
    if save_pdf:
        fig.savefig(plot_path_base + ".pdf", bbox_inches="tight")
    plt.close(fig)


def save_feature_analysis_outputs(
    output_dir: str,
    artifact_stem: str,
    feature_names: Sequence[str],
    importance_matrix: np.ndarray,
    window_end_dates: Sequence[int],
    metadata: Mapping[str, Any],
    feature_analysis_cfg: Mapping[str, Any],
) -> Dict[str, str]:
    feature_dir = os.path.join(
        output_dir, str(feature_analysis_cfg.get("output_subdir", "feature_importance"))
    )
    os.makedirs(feature_dir, exist_ok=True)

    summary_df = summarize_importance_matrix(feature_names, importance_matrix)
    rank_df = summary_df[["feature_name", "rank", "mean_score", "std_score"]].copy()

    feature_names_path = os.path.join(feature_dir, f"{artifact_stem}_feature_names.json")
    metadata_path = os.path.join(feature_dir, f"{artifact_stem}_metadata.json")
    summary_path = os.path.join(feature_dir, f"{artifact_stem}_summary.csv")
    rank_path = os.path.join(feature_dir, f"{artifact_stem}_rank.csv")
    window_scores_path = os.path.join(feature_dir, f"{artifact_stem}_importance_matrix.npy")
    window_dates_path = os.path.join(feature_dir, f"{artifact_stem}_window_end_dates.npy")
    plot_path_base = os.path.join(feature_dir, f"{artifact_stem}_rank_plot")

    with open(feature_names_path, "w", encoding="utf-8") as fh:
        json.dump(list(feature_names), fh, ensure_ascii=False, indent=2)
    with open(metadata_path, "w", encoding="utf-8") as fh:
        json.dump(dict(metadata), fh, ensure_ascii=False, indent=2)

    summary_df.to_csv(summary_path, index=False)
    rank_df.to_csv(rank_path, index=False)

    if bool(feature_analysis_cfg.get("save_window_scores", True)):
        np.save(window_scores_path, np.asarray(importance_matrix, dtype=np.float32))
        np.save(window_dates_path, np.asarray(window_end_dates, dtype=np.int64))

    if bool(feature_analysis_cfg.get("save_rank_plot", True)):
        plot_title = str(feature_analysis_cfg.get("plot_title", "")).strip()
        if not plot_title:
            plot_title = str(metadata.get("plot_title", artifact_stem))
        save_rank_plot(
            summary_df=summary_df,
            plot_path_base=plot_path_base,
            title=plot_title,
            save_png=bool(feature_analysis_cfg.get("save_png", True)),
            save_pdf=bool(feature_analysis_cfg.get("save_pdf", True)),
        )

    return {
        "feature_dir": feature_dir,
        "feature_names_path": feature_names_path,
        "metadata_path": metadata_path,
        "summary_path": summary_path,
        "rank_path": rank_path,
        "window_scores_path": window_scores_path,
        "window_dates_path": window_dates_path,
        "plot_path_base": plot_path_base,
    }


def save_composite_rank_outputs(
    output_dir: str,
    artifact_stem: str,
    rank_tables: Mapping[str, pd.DataFrame],
    *,
    save_png: bool = True,
    save_pdf: bool = True,
) -> Dict[str, str]:
    merged = None
    rank_columns = []
    for model_name, rank_df in rank_tables.items():
        if "feature_name" not in rank_df.columns or "rank" not in rank_df.columns:
            raise ValueError(
                f"Rank table for '{model_name}' must contain 'feature_name' and 'rank'"
            )
        curr = rank_df[["feature_name", "rank"]].copy()
        curr = curr.rename(columns={"rank": f"{model_name}_rank"})
        rank_columns.append(f"{model_name}_rank")
        merged = curr if merged is None else merged.merge(curr, on="feature_name", how="inner")

    if merged is None:
        raise ValueError("rank_tables must be non-empty")

    merged["average_rank"] = merged[rank_columns].mean(axis=1)
    ca_rank_columns = [
        col
        for col in rank_columns
        if col.lower().startswith("ca") and not col.lower().startswith("ipca")
    ]
    sort_columns = ["average_rank"] + ca_rank_columns + ["feature_name"]
    merged = merged.sort_values(
        by=sort_columns,
        ascending=[True] * len(sort_columns),
    ).reset_index(drop=True)
    merged["composite_rank"] = np.arange(1, len(merged) + 1, dtype=int)

    os.makedirs(output_dir, exist_ok=True)
    composite_path = os.path.join(output_dir, f"{artifact_stem}.csv")
    merged.to_csv(composite_path, index=False)

    plot_path_base = os.path.join(output_dir, f"{artifact_stem}_plot")
    if plt is not None:
        plot_df = merged.sort_values("composite_rank", ascending=True)
        fig_height = max(6, 0.32 * len(plot_df) + 1.5)
        fig, ax = plt.subplots(figsize=(10, fig_height))
        y_positions = np.arange(len(plot_df))
        for col in rank_columns:
            ax.scatter(plot_df[col], y_positions, label=col.replace("_rank", "").upper(), s=35)
        ax.plot(plot_df["average_rank"], y_positions, color="black", linewidth=1.0, label="Average rank")
        ax.scatter(plot_df["average_rank"], y_positions, color="black", s=25)
        ax.set_yticks(y_positions)
        ax.set_yticklabels(plot_df["feature_name"])
        ax.invert_yaxis()
        ax.set_xlabel("Rank")
        ax.set_ylabel("Feature")
        ax.set_title("Composite feature ranking")
        ax.legend(loc="lower right")
        fig.tight_layout()
        if save_png:
            fig.savefig(plot_path_base + ".png", dpi=200, bbox_inches="tight")
        if save_pdf:
            fig.savefig(plot_path_base + ".pdf", bbox_inches="tight")
        plt.close(fig)
    else:
        logging.warning(
            "matplotlib is unavailable; skipping composite rank plot '%s'", plot_path_base
        )

    return {
        "composite_path": composite_path,
        "plot_path_base": plot_path_base,
    }
