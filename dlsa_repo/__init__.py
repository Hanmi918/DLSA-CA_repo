"""
Top-level package for the refactored DLSA project.

This package intentionally separates:

1. configuration loading and validation,
2. Stage 1 artifact production,
3. Stage 2 policy evaluation,
4. numerical engine components that are fully self-contained inside
   ``DLSA_repo``.
"""

__all__ = [
    "shared",
    "stage1",
    "stage2",
]
