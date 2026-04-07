"""
Feature-subset helper exports.

The subset resolver still lives in ``feature_ranking.py`` because the original
implementation coupled ranking and subset selection closely. This wrapper gives
the new repo a dedicated import path for subset logic while preserving the
validated implementation.
"""

from .feature_ranking import resolve_feature_subset

__all__ = ["resolve_feature_subset"]
