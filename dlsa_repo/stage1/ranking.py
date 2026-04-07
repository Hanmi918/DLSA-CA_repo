"""
Compatibility wrapper around Stage 1 feature-ranking helpers.

Historically the ranking utilities lived in ``feature_ranking.py``. The repo
design discussion later converged on the more intention-revealing name
``ranking.py``. Re-exporting the functions here keeps both import styles valid
without duplicating logic.
"""

from .feature_ranking import *  # noqa: F401,F403

