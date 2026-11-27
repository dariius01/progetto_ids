"""
Modulo di Valutazione Comparativa e Benchmarking per il Primo Stadio del NIDS
Calcola metriche di accuratezza, recall malevolo, tempi di inferenza, throughput
e stila una classifica automatizzata multi-criterio per identificare il modello migliore.
"""

import time
import logging
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    matthews_corrcoef
)

from .config import Stage1Config

logger = logging.getLogger("Stage1Evaluator")


class Stage1Evaluator:
    """
    Esegue il benchmark completo e confronta Decision Tree, Random Forest,
    Extra Trees, XGBoost e LightGBM sul task di filtraggio binario.
    """

    def __init__(self, config: Optional[Stage1Config] = None):
        self.config = config or Stage1Config()
        self.results_history: Dict[str, Dict[str, Any]] = {}

    def evaluate_model(
        self,
        model: Any,
        model_name: str,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_test: pd.DataFrame,
        y_test: np.ndarray,
        threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Addestra (se non già addestrato) e valuta accuratamente un modello,
        misurando tempi di training, latenza di inferenza e tutte le metriche NIDS.
        """
        thresh = threshold if threshold is not None else self.config.DEFAULT_DECISION_THRESHOLD
        logger.info(f"--- Valutazione modello: {model_name} (Soglia decisionale={thresh}) ---")

        # 1. Misurazione Tempo di Addestramento
        t_start_train = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - t_start_train

        # 2. Misurazione Latenza e Throughput di Inferenza (Test Time)
        t_start_infer = time.perf_counter()
        if hasattr(model, "predict_proba"):
            y_probs = model.predict_proba(X_test)[:, 1]
            y_pred = (y_probs >= thresh).astype(int)
        else:
            y_pred = model.predict(X_test)
            y_probs = y_pred.astype(float)
        infer_time_total = time.perf_counter() - t_start_infer

        num_samples = len(X_test)
        throughput = num_samples / infer_time_total if infer_time_total > 0 else 0.0
        latency_us_per_sample = (infer_time_total / num_samples) * 1e6 if num_samples > 0 else 0.0

        # 3. Metriche di Classificazione (Positivo = 1 = Malevolo)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

        acc = accuracy_score(y_test, y_pred)
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
        mcc = matthews_corrcoef(y_test, y_pred)

        # FNR = False Negative Rate (attacchi sfuggiti)
        # FPR / FAR = False Positive Rate / False Alarm Rate (benigni inviati a CNN)
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        try:
            roc_auc = roc_auc_score(y_test, y_probs)
        except Exception:
            roc_auc = 0.5

        try:
            pr_auc = average_precision_score(y_test, y_probs)
        except Exception:
            pr_auc = 0.0

        metrics = {
            "model_name": model_name,
            "accuracy": float(acc),
            "balanced_accuracy": float(bal_acc),
            "recall_malicious": float(rec),
            "precision_malicious": float(prec),
            "specificity_benign": float(spec),
            "f1_malicious": float(f1),
            "mcc": float(mcc),
            "fnr_escape_rate": float(fnr),
            "fpr_false_alarm": float(fpr),
            "roc_auc": float(roc_auc),
            "pr_auc": float(pr_auc),
            "train_time_sec": float(train_time),
            "infer_time_total_sec": float(infer_time_total),
            "latency_us_per_flow": float(latency_us_per_sample),
            "throughput_flows_sec": float(throughput),
            "confusion_matrix": {
                "TN": int(tn), "FP": int(fp),
                "FN": int(fn), "TP": int(tp)
            },
            "decision_threshold": float(thresh),
            "model_instance": model
        }

        self.results_history[model_name] = metrics
        logger.info(
            f"[{model_name}] Recall: {rec*100:.2f}% | Acc: {acc*100:.2f}% | MCC: {mcc:.4f} | "
            f"FNR: {fnr*100:.2f}% | FAR: {fpr*100:.2f}% | Test Time: {infer_time_total:.4f}s"
        )
        return metrics

    def compare_all(
        self,
        models_dict: Dict[str, Any],
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_test: pd.DataFrame,
        y_test: np.ndarray,
        threshold: Optional[float] = None
    ) -> Tuple[pd.DataFrame, str, Any]:
        """
        Esegue il confronto tra tutti i modelli forniti, calcola lo score ponderato,
        determina il vincitore e restituisce la tabella comparativa riassuntiva.
        """
        self.results_history.clear()

        for name, model in models_dict.items():
            self.evaluate_model(
                model=model,
                model_name=name,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                threshold=threshold
            )

        rows = []
        for name, m in self.results_history.items():
            rows.append({
                "Modello": name,
                "Recall (Malevolo)": m["recall_malicious"],
                "F1-Score": m["f1_malicious"],
                "Precision": m["precision_malicious"],
                "Accuracy": m["accuracy"],
                "MCC": m["mcc"],
                "ROC-AUC": m["roc_auc"],
                "FNR (Sfuggiti %)": m["fnr_escape_rate"] * 100,
                "FAR / FPR (%)": m["fpr_false_alarm"] * 100,
                "Throughput (flussi/s)": m["throughput_flows_sec"],
                "Latenza (µs/flusso)": m["latency_us_per_flow"],
                "Train Time (s)": m["train_time_sec"],
                "Test Time (s)": m["infer_time_total_sec"]
            })

        df_comparison = pd.DataFrame(rows)

        throughputs = df_comparison["Throughput (flussi/s)"].clip(lower=0)
        max_log_tp = np.log1p(throughputs).max()
        if max_log_tp > 0:
            norm_throughput = np.log1p(throughputs) / max_log_tp
        else:
            norm_throughput = 0.0

        w = self.config.METRIC_WEIGHTS
        composite_score = (
            w.get("recall_malicious", 0.40) * df_comparison["Recall (Malevolo)"] +
            w.get("f1_malicious", 0.25) * df_comparison["F1-Score"] +
            w.get("roc_auc", 0.15) * df_comparison["ROC-AUC"] +
            w.get("throughput_score", 0.10) * norm_throughput +
            w.get("accuracy", 0.10) * df_comparison["Accuracy"]
        )

        df_comparison["Composite_Score"] = composite_score
        df_comparison = df_comparison.sort_values(by="Composite_Score", ascending=False).reset_index(drop=True)

        best_model_name = df_comparison.iloc[0]["Modello"]
        best_model_instance = self.results_history[best_model_name]["model_instance"]

        logger.info("\n" + "="*80)
        logger.info("CLASSIFICA FINALE MODELLI PRIMO STADIO:")
        logger.info("\n" + df_comparison.to_string(index=False))
        logger.info(f"\n--> MODELLO VINCITORE SELEZIONATO: {best_model_name}")
        logger.info("="*80)

        return df_comparison, best_model_name, best_model_instance

    def generate_detailed_markdown_report(self) -> str:
        """Genera un report markdown completo con metriche e spiegazione dei risultati."""
        if not self.results_history:
            return "Nessun risultato disponibile per generare il report."

        lines = [
            "# Report Comparativo - Stadio 1: Filtraggio Binario NIDS",
            "",
            "## 1. Obiettivo Operativo",
            "Il Primo Stadio deve analizzare ad alta velocità i flussi di rete e filtrare il traffico **benigno**, "
            "garantendo un **bassissimo tasso di falsi negativi (FNR)** in modo che gli attacchi non sfuggano "
            "e vengano passati al Secondo Stadio (CNN per classificazione specifica dell'attacco).",
            "",
            "## 2. Metriche dei Modelli Valutati",
            "| Modello | Accuracy | Recall Malevolo | Precision | F1-Score | MCC | FNR (% sfuggiti) | FAR / FPR (% a CNN) | ROC-AUC | Train Time (s) | Test Time (s) | Throughput (flussi/s) | Latenza (µs) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        ]

        for name, m in self.results_history.items():
            lines.append(
                f"| **{name}** | {m['accuracy']*100:.2f}% | {m['recall_malicious']*100:.2f}% | "
                f"{m['precision_malicious']*100:.2f}% | {m['f1_malicious']:.4f} | {m['mcc']:.4f} | "
                f"{m['fnr_escape_rate']*100:.2f}% | {m['fpr_false_alarm']*100:.2f}% | "
                f"{m['roc_auc']:.4f} | {m['train_time_sec']:.2f} | {m['infer_time_total_sec']:.4f} | "
                f"{m['throughput_flows_sec']:,.0f} | {m['latency_us_per_flow']:.2f} |"
            )

        lines.extend([
            "",
            "## 3. Matrici di Confusione",
            ""
        ])

        for name, m in self.results_history.items():
            cm = m["confusion_matrix"]
            lines.extend([
                f"### Modello: {name}",
                f"- **True Negatives (Benigni filtrati correttamente)**: {cm['TN']:,}",
                f"- **False Positives (Benigni inviati a CNN)**: {cm['FP']:,}",
                f"- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: {cm['FN']:,}",
                f"- **True Positives (Attacchi intercettati e passati a CNN)**: {cm['TP']:,}",
                ""
            ])

        return "\n".join(lines)