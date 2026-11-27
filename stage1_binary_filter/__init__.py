"""
Stage 1: Binary Filtering Module for Cascade NIDS
=================================================
Questo modulo implementa il primo stadio di un NIDS a cascata:
un filtro ad alte prestazioni basato su algoritmi di Machine Learning
(Decision Tree, Random Forest, Extra Trees, XGBoost, LightGBM)
progettato per separare rapidamente il traffico benigno da quello malevolo,
inoltrando quest'ultimo al secondo stadio (CNN).
"""

from .config import Stage1Config
from .data_preprocessor import FlowDataPreprocessor
from .model_factory import Stage1ModelFactory
from .evaluator import Stage1Evaluator
from .cascade_filter import CascadeFilter

__all__ = [
    "Stage1Config",
    "FlowDataPreprocessor",
    "Stage1ModelFactory",
    "Stage1Evaluator",
    "CascadeFilter",
]
