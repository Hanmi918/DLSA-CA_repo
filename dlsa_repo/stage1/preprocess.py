"""
Native Stage 1 preprocessing.

This module owns the transformation from raw CSV inputs in ``data/`` to the
preprocessed ``.npz`` files that every Stage 1 model consumes. Keeping this
logic inside the repo is essential for portability: a copied ``DLSA_repo``
must be able to regenerate its own preprocessed datasets by itself.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

from ..shared.paths import resolve_from_repo
from .schema import Stage1DatasetConfig
from .utils import (
    preprocess_daily_returns_dlap,
    preprocess_monthly_chars_dlap,
)


def derive_unnormalized_monthly_filename(monthly_data_filename: str) -> str:
    """
    Derive the unnormalized monthly-data filename from the normalized filename.

    The historical project convention has always been:

    - ``MonthlyData.npz`` -> ``MonthlyDataUnnormalized.npz``

    Reusing that rule keeps the migrated code numerically aligned with the old
    project while avoiding another config field that users would otherwise have
    to keep in sync manually.
    """

    return monthly_data_filename.replace(".npz", "Unnormalized.npz")


def ensure_preprocessed_dlap_data(dataset: Stage1DatasetConfig) -> Dict[str, Path]:
    """
    Ensure that the DLAP dataset has been preprocessed into repo-local files.

    Parameters
    ----------
    dataset:
        Typed dataset configuration parsed from the Stage 1 YAML.

    Returns
    -------
    dict
        Dictionary of resolved paths to the preprocessed files used by Stage 1
        model runners.
    """

    data_root = resolve_from_repo(dataset.data_root)
    data_root.mkdir(parents=True, exist_ok=True)

    monthly_data_filename = dataset.monthly_data_filename
    monthly_unnormalized_filename = derive_unnormalized_monthly_filename(
        monthly_data_filename
    )
    daily_returns_filename = dataset.daily_returns_filename
    permnos_filename = dataset.permnos_filename

    if dataset.preprocess_data:
        logging.info("Running native Stage 1 preprocessing for the DLAP dataset.")

        # First write the normalized monthly panel used by most factor models.
        preprocess_monthly_chars_dlap(
            monthly_characteristics_csv_path=str(
                resolve_from_repo(dataset.monthly_characteristics_csv_path)
            ),
            output_dir=str(data_root),
            characteristic_imputation=dataset.characteristic_imputation,
            characteristic_rank_transform=dataset.characteristic_rank_transform,
            save_filename=monthly_data_filename,
            permnos_filename=permnos_filename,
            begin_year=dataset.begin_year,
            end_year=dataset.end_year,
        )

        # Then write the unnormalized version because Stage 1 selection filters
        # still require raw magnitudes such as market capitalization.
        preprocess_monthly_chars_dlap(
            monthly_characteristics_csv_path=str(
                resolve_from_repo(dataset.monthly_characteristics_csv_path)
            ),
            output_dir=str(data_root),
            save_filename=monthly_data_filename,
            normalize_characteristics=False,
            characteristic_imputation=dataset.characteristic_imputation,
            characteristic_rank_transform=dataset.characteristic_rank_transform,
            permnos_filename=permnos_filename,
            begin_year=dataset.begin_year,
            end_year=dataset.end_year,
        )

        # Daily returns are aligned against the monthly permno axis to guarantee
        # that Stage 1 and Stage 2 operate over the same asset universe order.
        preprocess_daily_returns_dlap(
            daily_returns_csv_path=str(resolve_from_repo(dataset.daily_returns_csv_path)),
            risk_free_rate_csv_path=str(
                resolve_from_repo(dataset.risk_free_rate_csv_path)
            ),
            output_dir=str(data_root),
            begin_year=dataset.begin_year,
            end_year=dataset.end_year,
            save_filename=daily_returns_filename,
            permnos_filename=permnos_filename,
        )
    else:
        logging.info(
            "Skipping preprocessing because stage1.dataset.preprocess_data=False."
        )

    return {
        "data_root": data_root,
        "monthly_data_npz": data_root / monthly_data_filename,
        "monthly_data_unnormalized_npz": data_root / monthly_unnormalized_filename,
        "daily_returns_npz": data_root / daily_returns_filename,
        "permnos_npy": data_root / permnos_filename,
    }


def ensure_ff8_factor_csv(output_path: str | Path) -> Path:
    """
    Ensure that the Fama-French 8-factor CSV exists locally.

    A fully native and portable repo should not silently introduce a network
    dependency when copied to another machine. For that reason this helper only
    validates the presence of the required FF8 CSV; it does not download data
    behind the user's back.
    """

    output_path = Path(output_path).resolve()
    if not output_path.exists():
        raise FileNotFoundError(
            "Fama-French 8-factor CSV was not found at "
            f"'{output_path}'. Place the required file in the repo data "
            "directory before running the Fama-French Stage 1 model."
        )
    return output_path
