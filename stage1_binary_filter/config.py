"""
Configurazioni e parametri per il Primo Stadio (Filtraggio Binario) del NIDS a cascata.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any


@dataclass
class Stage1Config:
    # --- Gestione Label ---
    # Valori associati al traffico benigno (case-insensitive)
    BENIGN_LABELS: List[str] = field(default_factory=lambda: [
        "benign"
    ])
    # Usa Binary_Label creata per la Fase 1 (con fallback su Label)
    LABEL_COLUMN_NAMES: List[str] = field(default_factory=lambda: [
        "Binary_Label", "Label"
    ])

    # --- Colonne di Metadati da Scartare per Evitare Data Leakage ---
    # IP, timestamp, provenienza e colonne di etichetta non usate come target
    METADATA_COLUMNS: List[str] = field(default_factory=lambda: [
        "flow id", "flow_id", "source ip", "src ip", "source_ip", "src_ip",
        "destination ip", "dst ip", "destination_ip", "dst_ip",
        "timestamp", "time_stamp", "simillarhttp", "similarhttp",
        "source_day", "attack_category", "label", "binary_label"
    ])

    # --- Mappatura Alias disattivata per mantenere i nomi originali delle colonne ---
    COLUMN_ALIASES: Dict[str, str] = field(default_factory=dict)

    # --- Parametri di Preprocessing ---
    TEST_SIZE: float = 0.20
    VAL_SIZE: float = 0.10
    RANDOM_STATE: int = 42
    SCALER_TYPE: str = "robust"  # "robust", "standard", "minmax", o "none"
    IMPUTE_STRATEGY: str = "median"  # "median", "mean", "zero"
    REMOVE_OUTLIERS: bool = False
    OUTLIER_QUANTILE_HIGH: float = 0.999

    # --- Soglia di Decisione del Filtro Binario ---
    # Un valore inferiore a 0.5 rende il filtro più aggressivo nell'intercettare traffico malevolo
    # (riduce drasticamente i falsi negativi a scapito di qualche falso positivo in più inviato al 2° stadio)
    DEFAULT_DECISION_THRESHOLD: float = 0.10

    # --- Pesi per la Classifica Multi-Criterio dei Modelli ---
    # In un NIDS a cascata, il Recall malevolo è prioritario: un attacco mancato sfugge all'intero sistema!
    METRIC_WEIGHTS: Dict[str, float] = field(default_factory=lambda: {
        "recall_malicious": 0.40,  # Priorità assoluta: minimizzare False Negatives
        "f1_malicious": 0.25,      # Bilanciamento precisione / recall
        "roc_auc": 0.15,           # Capacità discriminativa globale
        "throughput_score": 0.10,  # Velocità di elaborazione flussi/sec
        "accuracy": 0.10           # Accuratezza complessiva
    })

    # --- Iperparametri Predefiniti per i 5 Algoritmi ---
    MODEL_HYPERPARAMS: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        "DecisionTree": {
            "max_depth": 15,
            "min_samples_split": 20,
            "min_samples_leaf": 10,
            "criterion": "gini",
            "class_weight": "balanced",
            "random_state": 42
        },
        "RandomForest": {
            "n_estimators": 100,
            "max_depth": 20,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "class_weight": "balanced",
            "n_jobs": -1,
            "random_state": 42
        },
        "ExtraTrees": {
            "n_estimators": 100,
            "max_depth": 22,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "class_weight": "balanced",
            "n_jobs": -1,
            "random_state": 42
        },
        "XGBoost": {
            "n_estimators": 120,
            "max_depth": 8,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "eval_metric": "logloss",
            "tree_method": "hist",
            "random_state": 42,
            "n_jobs": -1
        },
        "LightGBM": {
            "n_estimators": 400,
            "learning_rate": 0.05,
            "num_leaves": 127,
            "max_depth": 15,
            "min_child_samples": 20,
            "subsample": 0.9,
            "subsample_freq": 1,
            "colsample_bytree": 0.9,
            "reg_alpha": 1.0,
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1
        }
    })