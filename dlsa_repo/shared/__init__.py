"""
Shared infrastructure used by both Stage 1 and Stage 2.

The modules in this package deliberately avoid model-specific logic. Their job
is to provide the mechanical pieces that every part of the refactored project
needs:

- path resolution,
- configuration loading with inheritance,
- small reusable utilities that are independent of Stage 1 / Stage 2 model
  logic.
"""
