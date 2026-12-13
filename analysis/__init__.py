"""Track G (Sprint 4): results analysis.

Modules
-------
- ``analysis.bootstrap``: vectorised per-item metrics + percentile bootstrap CIs (same resamples as
  ``src.stats.bootstrap_ci``), paired differences.
- ``analysis.pipeline``: cache + gold -> every table (``run``); used by ``scripts/make_results.py``.
- ``analysis.figures``: every figure (PNG + PDF).
- ``analysis.errors``: stratified error-case selection (private raw list + public category table).
- ``analysis.report``: ``summary.md`` (numbers filled in from the computed tables) + markdown helpers.
- ``analysis.notebook``: template and execution of ``analysis/results.ipynb``.
"""
