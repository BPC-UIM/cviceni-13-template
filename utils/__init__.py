"""Verejne API balicku ``utils`` pro cviceni 13 (orchestrace pipeline).

Pomocny kod, ktery ridi beh ``cviceni_13.py``: vypisy hlasek, prepravky
na vysledky jednotlivych fazi, adapter modelu ``scikit-learn`` na rozhrani
``BaseClassifier`` a spolecne kroky experimentu (sestaveni naivniho Bayese
z konfigurace, porovnani se ``sklearn``, srovnavaci smycka). Cely balicek
je **predvyplneny**, zadny studentsky ukol, zadny ``NotImplementedError``.

Verejne API
-----------
- ``banner`` / ``report_not_done`` / ``report_implementation_error`` /
  ``report_data_error`` / ``report_skipped`` / ``report_check`` -- jednotne
  hlasky pipeline
- ``SplitData`` / ``SklearnAgreement`` / ``ComparisonRow`` -- prepravky s vysledky fazi
- ``SklearnClassifier`` -- adapter odhadovace ``sklearn`` (+ standardizace)
- ``split_dataset`` -- stratifikovane rozdeleni do ``SplitData``
- ``build_nbc`` -- ``GaussianNB`` s tovarnou strategii z ``config.yaml``
- ``compare_with_sklearn`` -- rozdily vlastniho modelu a ``sklearn.naive_bayes.GaussianNB``
- ``count_underflow`` -- kolik soucinu hustot by podteklo na 0
- ``build_comparison_models`` / ``compare_models`` -- modely a smycka srovnani (faze B3)

**Tento soubor neupravujte.**
"""

from __future__ import annotations

from utils.adapter import SklearnClassifier
from utils.containers import ComparisonRow, SklearnAgreement, SplitData
from utils.experiment import (
    build_comparison_models,
    build_nbc,
    compare_models,
    compare_with_sklearn,
    count_underflow,
    split_dataset,
)
from utils.reporting import (
    banner,
    report_check,
    report_data_error,
    report_implementation_error,
    report_not_done,
    report_skipped,
)

__all__ = [
    "banner",
    "report_not_done",
    "report_implementation_error",
    "report_data_error",
    "report_skipped",
    "report_check",
    "SplitData",
    "SklearnAgreement",
    "ComparisonRow",
    "SklearnClassifier",
    "split_dataset",
    "build_nbc",
    "compare_with_sklearn",
    "count_underflow",
    "build_comparison_models",
    "compare_models",
]
