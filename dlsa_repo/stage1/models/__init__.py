"""
Native Stage 1 factor model implementations.

These modules are migrated into ``DLSA_repo`` so that Stage 1 can run without
depending on any external project tree. The public exports are the validated
numerical model classes used by the Stage 1 runner.
"""

from .ca import CAResidualModelDLAP
from .fama_french import FamaFrenchResidualModelDLAP
from .ipca import IPCAResidualModelDLAP
from .pca import PCAResidualModelDLAP

__all__ = [
    "CAResidualModelDLAP",
    "FamaFrenchResidualModelDLAP",
    "IPCAResidualModelDLAP",
    "PCAResidualModelDLAP",
]
