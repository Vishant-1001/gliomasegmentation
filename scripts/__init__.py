"""Top-level ``src/metrics.py`` re-exporting all exact competition evaluation metrics (Section 29).

Allows importing directly via ``from src.metrics import evaluate_patient_predictions, ...`` or
``import src.metrics as metrics`` cleanly alongside the modular ``src/metrics/`` package.
"""

# Note: In Python, when a package directory ``src/metrics/`` and module ``src/metrics.py`` share a stem,
# Python prioritizes the package directory ``src/metrics/__init__.py`` (which already exports the full API).
# We keep ``src/metrics/__init__.py`` as the canonical import surface so ``from src.metrics import ...`` works everywhere.
