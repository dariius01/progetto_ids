"""
Script di Tuning Automatico degli Iperparametri per i 5 modelli dello Stadio 1.
Cerca le combinazioni migliori su (X_train -> X_val) massimizzando il ROC-AUC
(indipendente dalla soglia) e stampa i dizionari pronti per model_factory.py.
"""

import os
import json
import time
import argparse
import logging
from typing import Dict, Any, List, Optional

import numpy as np
from sklearn.model_selection import ParameterSampler
from sklearn.metrics import roc_auc_score, recall_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from .config import Stage1Config
from .data_preprocessor import FlowDataPreprocessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TuneModels")


def get_search_spaces() -> Dict[str, Dict[str, Any]]:
    """Definisce spazi di ricerca, parametri fissi e numero di iterazioni per modello."""
    return {
        "LightGBM": {
            "cls": LGBMClassifier,
            "n_iter": 20,
            "fixed": {
                "class_weight": "balanced",
                "random_state": 42,
                "n_jobs": -1,
                "verbose": -1,
            },
            "grid": {
                "n_estimators": [250, 400, 600],
                "learning_rate": [0.03, 0.05, 0.1],
                "num_leaves": [63, 127, 255],
                "max_depth": [-1, 15, 20],
                "min_child_samples": [20, 50, 100],
                "subsample": [0.7, 0.8, 0.9],
                "subsample_freq": [1],
                "colsample_bytree": [0.7, 0.8, 0.9],
                "reg_alpha": [0.0, 0.1, 1.0],
            },
        },
        "XGBoost": {
            "cls": XGBClassifier,
            "n_iter": 20,
            "fixed": {
                "eval_metric": "logloss",
                "tree_method": "hist",
                "random_state": 42,
                "n_jobs": -1,
            },
            "grid": {
                "n_estimators": [200, 350, 500],
                "max_depth": [6, 8, 10, 12],
                "learning_rate": [0.03, 0.05, 0.1],
                "min_child_weight": [1, 3, 5],
                "subsample": [0.7, 0.8, 0.9],
                "colsample_bytree": [0.6, 0.8, 1.0],
                "reg_lambda": [1.0, 5.0, 10.0],
            },
        },
        "DecisionTree": {
            "cls": DecisionTreeClassifier,
            "n_iter": 15,
            "fixed": {
                "class_weight": "balanced",
                "random_state": 42,
            },
            "grid": {
                "max_depth": [15, 20, 25, 30, None],
                "min_samples_split": [2, 5, 10, 20],
                "min_samples_leaf": [1, 2, 5, 10],
                "criterion": ["gini", "entropy"],
            },
        },
        "RandomForest": {
            "cls": RandomForestClassifier,
            "n_iter": 8,
            "fixed": {
                "class_weight": "balanced",
                "random_state": 42,
                "n_jobs": -1,
            },
            "grid": {
                "n_estimators": [200, 300, 400],
                "max_depth": [20, 28, 35, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
                "max_features": ["sqrt", 0.3, 0.5],
            },
        },
        "ExtraTrees": {
            "cls": ExtraTreesClassifier,
            "n_iter": 8,
            "fixed": {
                "class_weight": "balanced",
                "random_state": 42,
                "n_jobs": -1,
            },
            "grid": {
                "n_estimators": [200, 300, 400],
                "max_depth": [22, 30, 40, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
                "max_features": ["sqrt", 0.3, 0.5],
            },
        },
    }


def tune_pipeline(
    data_path: str,
    output_dir: str = "stage1_tuning_output",
    selected_models: Optional[str] = None,
    threshold_check: float = 0.10,
    n_iter_override: Optional[int] = None,
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    config = Stage1Config(DEFAULT_DECISION_THRESHOLD=threshold_check)
    preprocessor = FlowDataPreprocessor(config=config)

    logger.info(f"Caricamento dataset da: {data_path}")
    raw_df = preprocessor.load_and_merge_csv(data_path)
    splits = preprocessor.prepare_dataset_splits(raw_df)

    X_train = splits["X_train"]
    y_train = splits["y_train"]
    X_val = splits.get("X_val", splits["X_test"])
    y_val = splits.get("y_val", splits["y_test"])

    spaces = get_search_spaces()
    if selected_models and selected_models.lower() != "all":
        wanted = [m.strip().lower() for m in selected_models.split(",")]
        spaces = {
            k: v for k, v in spaces.items()
            if k.lower() in wanted or any(w in k.lower() for w in wanted)
        }

    if not spaces:
        raise ValueError("Nessun modello valido selezionato per il tuning.")

    best_results: Dict[str, Any] = {}

    for model_name, spec in spaces.items():
        n_iter = n_iter_override if n_iter_override is not None else spec["n_iter"]
        samples: List[Dict[str, Any]] = list(
            ParameterSampler(spec["grid"], n_iter=n_iter, random_state=42)
        )

        logger.info("\n" + "=" * 70)
        logger.info(f"TUNING MODELLO: {model_name} ({len(samples)} configurazioni)")
        logger.info("=" * 70)

        best_auc = -1.0
        best_params = None
        best_stats = None

        for idx, sampled_params in enumerate(samples, start=1):
            full_params = {**sampled_params, **spec["fixed"]}
            model = spec["cls"](**full_params)

            t0 = time.perf_counter()
            model.fit(X_train, y_train)
            train_time = time.perf_counter() - t0

            y_probs = model.predict_proba(X_val)[:, 1]
            roc_auc = roc_auc_score(y_val, y_probs)

            # Controllo informativo a soglia threshold_check (es. 0.10)
            y_pred = (y_probs >= threshold_check).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_val, y_pred, labels=[0, 1]).ravel()
            rec = recall_score(y_val, y_pred, pos_label=1, zero_division=0)
            far = fp / (fp + tn) if (fp + tn) > 0 else 0.0

            is_best = roc_auc > best_auc
            marker = " <-- BEST" if is_best else ""
            logger.info(
                f"[{model_name} {idx:02d}/{len(samples)}] "
                f"ROC-AUC: {roc_auc:.5f} | @t={threshold_check}: Recall={rec*100:.2f}%, "
                f"FAR={far*100:.2f}% | Fit: {train_time:.2f}s{marker}"
            )

            if is_best:
                best_auc = roc_auc
                best_params = full_params
                best_stats = {
                    "roc_auc": float(roc_auc),
                    "recall_at_thresh": float(rec),
                    "far_at_thresh": float(far),
                    "train_time_sec": float(train_time),
                }

        best_results[model_name] = {
            "best_stats": best_stats,
            "best_params": best_params,
        }

    # Salvataggio JSON
    out_json = os.path.join(output_dir, "best_hyperparams.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(best_results, f, indent=4)

    # Stampa riepilogo pronto da copiare in model_factory.py
    print("\n" + "=" * 80)
    print("RIEPILOGO MIGLIORI IPERPARAMETRI (ordinati per ROC-AUC su Validation Set)")
    print("=" * 80)

    ranked = sorted(
        best_results.items(),
        key=lambda x: x[1]["best_stats"]["roc_auc"],
        reverse=True,
    )
    for name, res in ranked:
        s = res["best_stats"]
        print(
            f"- {name:13s} | ROC-AUC: {s['roc_auc']:.5f} | "
            f"@t={threshold_check}: Recall={s['recall_at_thresh']*100:.2f}%, "
            f"FAR={s['far_at_thresh']*100:.2f}% | Fit: {s['train_time_sec']:.2f}s"
        )

    print("\nDizionari pronti per model_factory.py:\n")
    for name, res in ranked:
        print(f'"{name}": {json.dumps(res["best_params"], indent=4)},')

    logger.info(f"\nRisultati salvati in: {out_json}")
    return best_results


def main():
    parser = argparse.ArgumentParser(
        description="Tuning Iperparametri Stadio 1 NIDS su Validation Set"
    )
    parser.add_argument(
        "--data-path", "-d", type=str, required=True,
        help="Percorso al CSV di CIC-IDS2018"
    )
    parser.add_argument(
        "--output-dir", "-o", type=str, default="stage1_tuning_output",
        help="Cartella di output per best_hyperparams.json"
    )
    parser.add_argument(
        "--models", "-m", type=str, default="all",
        help="Modelli da ottimizzare separati da virgola (es. LightGBM,XGBoost) o 'all'"
    )
    parser.add_argument(
        "--threshold", "-t", type=float, default=0.10,
        help="Soglia usata solo per mostrare Recall/FAR indicativi nei log (default: 0.10)"
    )
    parser.add_argument(
        "--n-iter", "-n", type=int, default=None,
        help="Sovrascrive il numero di combinazioni casuali per tutti i modelli"
    )

    args = parser.parse_args()
    tune_pipeline(
        data_path=args.data_path,
        output_dir=args.output_dir,
        selected_models=args.models,
        threshold_check=args.threshold,
        n_iter_override=args.n_iter,
    )


if __name__ == "__main__":
    main()