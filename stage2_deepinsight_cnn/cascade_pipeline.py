"""
Pipeline Completa End-to-End del NIDS a Cascata (Stadio 1 + Stadio 2)
Collega CascadeFilter (Fase 1 ML) -> Stage2DataPreprocessor -> DeepInsightConverter -> CNN (Fase 2).
"""

import os
import json
import time
import logging
import argparse
from typing import Dict, Any
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

from stage1_binary_filter.cascade_filter import CascadeFilter
from .config import Stage2Config
from .stage2_data_preprocessor import Stage2DataPreprocessor
from .cnn_model import Stage2CNNTrainer

logger = logging.getLogger("FullCascadeNIDS")


class FullCascadeNIDS:
    """
    Orchestratore completo a cascata:
    1. Lo Stadio 1 (CascadeFilter) filtra rapidamente il traffico benigno.
    2. Stage2DataPreprocessor pulisce le feature dei flussi sospetti inoltrati.
    3. DeepInsightConverter (interno a Stage2CNNTrainer) trasforma i flussi in immagini 2D
       e la CNN classifica le macro-categorie ('Attack_Category').
    """

    def __init__(
        self,
        stage1_filter: CascadeFilter,
        stage2_preprocessor: Stage2DataPreprocessor,
        stage2_trainer: Stage2CNNTrainer
    ):
        self.stage1 = stage1_filter
        self.stage2_preprocessor = stage2_preprocessor
        self.stage2 = stage2_trainer

    @classmethod
    def load(cls, stage1_filter_path: str, stage2_model_dir: str, device: str = "auto") -> "FullCascadeNIDS":
        stage1 = CascadeFilter.load(stage1_filter_path)
        s2_prep = Stage2DataPreprocessor.load(os.path.join(stage2_model_dir, "stage2_data_preprocessor.joblib"))
        stage2 = Stage2CNNTrainer.load(stage2_model_dir, device=device)
        return cls(stage1_filter=stage1, stage2_preprocessor=s2_prep, stage2_trainer=stage2)

    def predict(self, raw_flows_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Esegue l'inferenza completa a cascata su un batch di flussi grezzi.
        """
        t0 = time.perf_counter()
        if raw_flows_df.empty:
            return {"predictions_df": pd.DataFrame(), "summary": {}}

        # --- STADIO 1: Filtraggio Binario ---
        s1_out = self.stage1.filter_traffic(raw_flows_df, preserve_metadata=True)
        benign_df = s1_out["benign_flows"].copy()
        forwarded_df = s1_out["stage2_malicious_flows"].copy()

        benign_df["final_prediction"] = "Benign"
        benign_df["decided_by_stage"] = "Stage1"
        benign_df["stage2_confidence"] = 1.0 - benign_df["stage1_malicious_prob"]

        # --- STADIO 2: Preprocessing + DeepInsight + CNN sui flussi inoltrati ---
        if not forwarded_df.empty:
            X_s2_clean = self.stage2_preprocessor.transform_features(forwarded_df)
            s2_probs = self.stage2.predict_proba(X_s2_clean)
            s2_pred_idx = np.argmax(s2_probs, axis=1)
            s2_pred_labels = self.stage2_preprocessor.decode_labels(s2_pred_idx)
            s2_conf = np.max(s2_probs, axis=1)

            forwarded_df["final_prediction"] = s2_pred_labels
            forwarded_df["decided_by_stage"] = "Stage2_CNN"
            forwarded_df["stage2_confidence"] = s2_conf
        else:
            forwarded_df["final_prediction"] = pd.Series(dtype=str)
            forwarded_df["decided_by_stage"] = pd.Series(dtype=str)
            forwarded_df["stage2_confidence"] = pd.Series(dtype=float)

        combined_df = pd.concat([benign_df, forwarded_df], axis=0).sort_index()
        total_elapsed = time.perf_counter() - t0

        summary = {
            "total_flows": len(raw_flows_df),
            "filtered_by_stage1": len(benign_df),
            "analyzed_by_stage2_cnn": len(forwarded_df),
            "stage1_reduction_pct": (len(benign_df) / len(raw_flows_df)) * 100.0,
            "final_category_counts": combined_df["final_prediction"].value_counts().to_dict(),
            "total_elapsed_sec": total_elapsed,
            "cascade_throughput_flows_sec": len(raw_flows_df) / total_elapsed if total_elapsed > 0 else 0.0
        }

        logger.info(
            f"Cascata completata in {total_elapsed:.3f}s ({summary['cascade_throughput_flows_sec']:,.0f} flussi/s) | "
            f"Filtrati da Fase 1: {summary['stage1_reduction_pct']:.1f}% | "
            f"Analizzati da CNN Fase 2: {summary['analyzed_by_stage2_cnn']:,}"
        )

        return {
            "predictions_df": combined_df,
            "summary": summary
        }


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(
        description="Valutazione End-to-End della Cascata NIDS (Stadio 1 + Stadio 2) sul Test Set."
    )
    parser.add_argument("--dataset-path", "-d", type=str, default=None,
                        help="Percorso al dataset CSV (default: Stage2Config.DEFAULT_DATASET_PATH)")
    parser.add_argument("--stage1-filter", "-f", type=str, default=None,
                        help="Percorso a stage1_best_filter.joblib (auto-rilevato se omesso)")
    parser.add_argument("--stage2-model-dir", "-m", type=str,
                        default=os.path.join("stage2_final_resnet", "stage2_model"),
                        help="Cartella contenente i file salvati dello Stadio 2")
    parser.add_argument("--output-dir", "-o", type=str, default="stage2_final_resnet",
                        help="Cartella dove salvare il report JSON finale")
    parser.add_argument("--device", type=str, default="cpu", help="Device PyTorch ('cpu', 'cuda', 'auto')")
    args = parser.parse_args()

    config = Stage2Config()
    dataset_path = args.dataset_path or config.DEFAULT_DATASET_PATH

    s2_prep = Stage2DataPreprocessor.load(
        os.path.join(args.stage2_model_dir, "stage2_data_preprocessor.joblib")
    )
    stage1_path = s2_prep._resolve_filter_path(args.stage1_filter)

    # Ricostruisce l'esatto Test Set vergine (20% = 87.730 flussi) senza data leakage
    splits = s2_prep.prepare_stage2_splits(
        dataset_path=dataset_path,
        stage1_filter_path=stage1_path,
    )

    # Recupera le righe GREZZE originali del CSV (non già scalate!)
    raw_df = s2_prep.stage1_preprocessor.load_and_merge_csv(dataset_path)
    raw_test_df = raw_df.loc[splits["X_test_full_df"].index]

    cascade = FullCascadeNIDS.load(
        stage1_filter_path=stage1_path,
        stage2_model_dir=args.stage2_model_dir,
        device=args.device,
    )

    # Inferenza completa Stadio 1 + Stadio 2 sui flussi grezzi
    res = cascade.predict(raw_test_df)
    summary = res["summary"]
    y_true = s2_prep.decode_labels(splits["y_test_full_multi"])
    y_pred = res["predictions_df"].loc[raw_test_df.index, "final_prediction"].values
    class_names = splits["class_names"]

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    report_txt = classification_report(y_true, y_pred, labels=class_names, digits=4, zero_division=0)

    print("\n" + "=" * 72)
    print("RISULTATI COMPLESSIVI CASCATA NIDS (STADIO 1 + STADIO 2) - TEST SET")
    print("=" * 72)
    print(f"Flussi totali valutati : {summary['total_flows']:,}")
    print(f"Bloccati da Stadio 1   : {summary['filtered_by_stage1']:,} ({summary['stage1_reduction_pct']:.2f}%)")
    print(f"Analizzati da Stadio 2 : {summary['analyzed_by_stage2_cnn']:,}")
    print(f"Throughput complessivo : {summary['cascade_throughput_flows_sec']:,.0f} flussi/s")
    print(f"Accuracy Globale       : {acc * 100:.2f}%")
    print(f"Macro-F1 Globale       : {macro_f1:.4f}")
    print(f"Weighted-F1 Globale    : {weighted_f1:.4f}")
    print("-" * 72)
    print(report_txt)

    os.makedirs(args.output_dir, exist_ok=True)
    out_json = os.path.join(args.output_dir, "full_cascade_test_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                **summary,
                "overall_accuracy": float(acc),
                "overall_macro_f1": float(macro_f1),
                "overall_weighted_f1": float(weighted_f1),
                "confusion_matrix": confusion_matrix(y_true, y_pred, labels=class_names).tolist(),
                "class_names": class_names,
            },
            f,
            indent=2,
        )
    print(f"Report completo salvato in: {out_json}")


if __name__ == "__main__":
    main()