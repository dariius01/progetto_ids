"""
Configurazioni e parametri per il Secondo Stadio (DeepInsight + CNN) del NIDS a cascata.
"""

import os
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class Stage2Config:
    # --- Percorsi di Riferimento ---
    DEFAULT_DATASET_PATH: str = os.path.join("dataset", "cicids2018_compact_sort.csv")
    DEFAULT_STAGE1_FILTER_PATHS: List[str] = field(default_factory=lambda: [
        os.path.join("stage1_test", "new_stage1_test_t01", "stage1_best_filter.joblib"),
        os.path.join("stage1_test", "stage1_output_t01", "stage1_best_filter.joblib"),
        os.path.join("stage1_test", "stage1_output", "stage1_best_filter.joblib"),
        os.path.join("stage1_output", "stage1_best_filter.joblib"),
    ])

    # --- Colonne Target e Metadati ---
    TARGET_COLUMN: str = "Attack_Category"
    LABEL_COLUMN_NAMES: List[str] = field(default_factory=lambda: [
        "Attack_Category", "attack_category", "Label", "label"
    ])
    METADATA_COLUMNS: List[str] = field(default_factory=lambda: [
        "flow id", "flow_id", "source ip", "src ip", "source_ip", "src_ip",
        "destination ip", "dst ip", "destination_ip", "dst_ip", "src port",
        "timestamp", "time_stamp", "simillarhttp", "similarhttp",
        "source_day", "attack_category", "label", "binary_label",
        "stage1_malicious_prob", "stage1_prediction"
    ])

    # --- Parametri DeepInsight (pyDeepInsight) ---
    IMAGE_SIZE: Tuple[int, int] = (32, 32)
    FEATURE_EXTRACTOR: str = "tsne"       # "tsne", "pca", "kpca"
    TSNE_METRIC: str = "cosine"           # "cosine" o "euclidean"
    TSNE_PERPLEXITY: float = 30.0
    DISCRETIZATION: str = "lsa"           # "lsa" evita collisioni tra le 70 feature su 32x32
    USE_LOG_SCALER: bool = True           # Norm2Scaler di pyDeepInsight dopo shift

    # --- Parametri Suddivisione Dataset ---
    TEST_SIZE: float = 0.20
    VAL_SIZE: float = 0.10
    BENIGN_TN_KEEP_RATIO: float = 0.15    # Quota di Benign TN mantenuti nel Train della CNN
    RANDOM_STATE: int = 42

    # --- Parametri Addestramento CNN (PyTorch / torchvision) ---
    MODEL_BACKBONE: str = "resnet18"
    PRETRAINED: bool = False                  # True per pesi ImageNet (transfer learning)
    ADAPT_SMALL_INPUT_STRIDE: bool = True     # Adatta conv1 (3x3, stride=1) e rimuove maxpool iniziale per immagini 32x32
    BATCH_SIZE: int = 128
    EPOCHS: int = 20
    LEARNING_RATE: float = 1e-3
    WEIGHT_DECAY: float = 1e-4
    DROPOUT_RATE: float = 0.30
    EARLY_STOPPING_PATIENCE: int = 5
    USE_CLASS_WEIGHTS: bool = True        # Fondamentale per classi rare come Web_Attacks
    MAX_CLASS_WEIGHT: float = 20.0        # Limite superiore per evitare instabilità su classi rarissime
    NUM_WORKERS: int = 0                  # 0 per massima compatibilità su Windows
    DEVICE: str = "auto"                  # "auto", "cuda", "cpu"
    PRECOMPUTE_IMAGES: bool = True       # False = trasformazione on-the-fly per risparmiare RAM