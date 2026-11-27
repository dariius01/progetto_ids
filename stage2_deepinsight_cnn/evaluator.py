"""
Modulo di Valutazione per lo Stadio 2 (DeepInsight + CNN)
Calcola Accuracy, Macro-F1, Weighted-F1, metriche per singola macro-categoria,
matrice di confusione, tempi di inferenza e genera report Markdown + grafici.
"""

import os
import time
import logging
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)

from .cnn_model import Stage2CNNTrainer

logger = logging.getLogger("Stage2Evaluator")


class Stage2Evaluator:
    """Valuta le prestazioni della CNN su immagini DeepInsight per le macro-categorie di attacco."""

    def evaluate(
        self,
        trainer: Stage2CNNTrainer,
        X_test_scaled: np.ndarray,
        y_test: np.ndarray,
        class_names: List[str],
        output_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """Esegue la valutazione completa sul test set e salva report e confusion matrix."""
        logger.info(f"Valutazione CNN Stadio 2 su {len(X_test_scaled):,} flussi...")

        t0 = time.perf_counter()
        y_probs = trainer.predict_proba(X_test_scaled)
        y_pred = np.argmax(y_probs, axis=1)
        infer_time = time.perf_counter() - t0

        n_samples = len(X_test_scaled)
        throughput = n_samples / infer_time if infer_time > 0 else 0.0
        latency_us = (infer_time / n_samples) * 1e6 if n_samples > 0 else 0.0

        acc = float(accuracy_score(y_test, y_pred))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        macro_prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        macro_rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))

        labels_idx = list(range(len(class_names)))
        cm = confusion_matrix(y_test, y_pred, labels=labels_idx)
        cls_report_dict = classification_report(
            y_test, y_pred, labels=labels_idx, target_names=class_names,
            output_dict=True, zero_division=0
        )
        cls_report_str = classification_report(
            y_test, y_pred, labels=labels_idx, target_names=class_names,
            zero_division=0
        )

        logger.info(
            f"[Stage 2 CNN] Accuracy: {acc*100:.2f}% | Macro-F1: {macro_f1:.4f} | "
            f"Weighted-F1: {weighted_f1:.4f} | Throughput: {throughput:,.0f} flussi/s"
        )
        logger.info("\n" + cls_report_str)

        results = {
            "accuracy": acc,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "macro_precision": macro_prec,
            "macro_recall": macro_rec,
            "infer_time_sec": infer_time,
            "throughput_flows_sec": throughput,
            "latency_us_per_flow": latency_us,
            "confusion_matrix": cm,
            "class_names": class_names,
            "classification_report": cls_report_dict,
            "y_pred": y_pred,
            "y_probs": y_probs
        }

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            self._save_markdown_report(results, os.path.join(output_dir, "stage2_report.md"))
            self._save_confusion_matrix_plot(
                cm, class_names, os.path.join(output_dir, "stage2_confusion_matrix.png")
            )

        return results

    def _save_markdown_report(self, res: Dict[str, Any], filepath: str) -> None:
        lines = [
            "# Report Valutazione - Stadio 2: DeepInsight + CNN",
            "",
            "## 1. Metriche Globali",
            f"- **Accuracy**: {res['accuracy']*100:.2f}%",
            f"- **Macro-F1**: {res['macro_f1']:.4f}",
            f"- **Weighted-F1**: {res['weighted_f1']:.4f}",
            f"- **Macro-Precision**: {res['macro_precision']*100:.2f}%",
            f"- **Macro-Recall**: {res['macro_recall']*100:.2f}%",
            f"- **Throughput (DeepInsight + CNN)**: {res['throughput_flows_sec']:,.0f} flussi/s",
            f"- **Latenza media**: {res['latency_us_per_flow']:.2f} µs/flusso",
            "",
            "## 2. Prestazioni per Macro-Categoria",
            "| Macro-Categoria | Precision | Recall | F1-Score | Support |",
            "| :--- | :---: | :---: | :---: | :---: |"
        ]

        rep = res["classification_report"]
        for cname in res["class_names"]:
            if cname in rep:
                m = rep[cname]
                lines.append(
                    f"| **{cname}** | {m['precision']*100:.2f}% | {m['recall']*100:.2f}% | "
                    f"{m['f1-score']:.4f} | {int(m['support']):,} |"
                )

        with open(filepath, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        logger.info(f"Report Stadio 2 salvato in: {filepath}")

    def _save_confusion_matrix_plot(self, cm: np.ndarray, class_names: List[str], filepath: str) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title("Matrice di Confusione - Stadio 2 (DeepInsight + CNN)")
        plt.colorbar(im, ax=ax)

        tick_marks = np.arange(len(class_names))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(class_names)

        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black"
                )

        ax.set_ylabel("Classe Reale")
        ax.set_xlabel("Classe Predetta")
        plt.tight_layout()
        plt.savefig(filepath, dpi=150)
        plt.close(fig)
        logger.info(f"Matrice di confusione salvata in: {filepath}")
