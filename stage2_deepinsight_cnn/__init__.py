"""
Stage 2: DeepInsight + CNN Classification Module for Cascade NIDS
================================================================
Questo modulo implementa il secondo stadio del NIDS a cascata con netta
separazione delle responsabilità:
1. Stage2DataPreprocessor: riceve e pulisce i flussi inoltrati dallo Stadio 1.
2. DeepInsightConverter: converte le feature tabulari pulite in immagini 2D
   tramite pyDeepInsight (alok-ai-lab/pyDeepInsight), senza fare preprocessing.
3. DeepInsightCNN / Stage2CNNTrainer: addestra e valuta la CNN sulle immagini.
"""

from .config import Stage2Config
from .stage2_data_preprocessor import Stage2DataPreprocessor
from .deepinsight_converter import DeepInsightConverter
from .cnn_model import DeepInsightCNN, Stage2CNNTrainer
from .evaluator import Stage2Evaluator
from .cascade_pipeline import FullCascadeNIDS

__all__ = [
    "Stage2Config",
    "Stage2DataPreprocessor",
    "DeepInsightConverter",
    "DeepInsightCNN",
    "Stage2CNNTrainer",
    "Stage2Evaluator",
    "FullCascadeNIDS",
]