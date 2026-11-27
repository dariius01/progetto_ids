"""
Classe Operativa per il Filtraggio a Cascata (Fase 1 -> Fase 2)
Isola il traffico benigno ed esporta/inoltra il traffico malevolo con relativi metadati
pronto per l'elaborazione convoluzionale (CNN) del Secondo Stadio.
"""

import os
import time
import logging
from typing import Dict, Any, Optional, Tuple, Union
import numpy as np
import pandas as pd
import joblib

from .config import Stage1Config
from .data_preprocessor import FlowDataPreprocessor

logger = logging.getLogger("CascadeFilter")


class CascadeFilter:
    """
    Rappresenta l'istanza di produzione/inferenza del Primo Stadio del NIDS.
    Incapsula il modello di ML selezionato, il preprocessor e la logica di instradamento
    del traffico a cascata.
    """

    def __init__(
        self,
        model: Any,
        preprocessor: FlowDataPreprocessor,
        model_name: str = "TrainedModel",
        threshold: Optional[float] = None,
        config: Optional[Stage1Config] = None
    ):
        self.model = model
        self.preprocessor = preprocessor
        self.model_name = model_name
        self.config = config or Stage1Config()
        self.threshold = threshold if threshold is not None else self.config.DEFAULT_DECISION_THRESHOLD

    def set_threshold(self, threshold: float) -> None:
        """Modifica la soglia di sensibilità del filtro binario (0.0 < threshold < 1.0)."""
        if not (0.0 < threshold < 1.0):
            raise ValueError("La soglia deve essere compresa tra 0.0 e 1.0")
        self.threshold = threshold
        logger.info(f"Soglia di decisione aggiornata a: {self.threshold:.3f}")

    def filter_traffic(
        self,
        raw_flows_df: pd.DataFrame,
        preserve_metadata: bool = True
    ) -> Dict[str, Any]:
        """
        Elabora un batch di flussi di rete grezzi (da CICFlowMeter o CIC-IDS2018):
        - Separa il traffico benigno (filtrato/autorizzato) da quello malevolo.
        - Arricchisce il traffico malevolo con lo score di confidenza.
        - Preserva i metadati di rete (IP sorgente/destinazione, porte, timestamp)
          per consentire al 2° stadio (CNN) e agli analisti SOC la correlazione.
        
        Ritorna un dizionario:
        {
            "benign_flows": pd.DataFrame,
            "stage2_malicious_flows": pd.DataFrame,
            "summary_stats": dict
        }
        """
        t0 = time.perf_counter()
        if raw_flows_df.empty:
            return {
                "benign_flows": pd.DataFrame(),
                "stage2_malicious_flows": pd.DataFrame(),
                "summary_stats": {"total_flows": 0, "benign_count": 0, "malicious_count": 0}
            }

        # 1. Pulizia e trasformazione feature numeriche
        X_processed = self.preprocessor.transform(raw_flows_df)

        # 2. Calcolo probabilità di malevolenza
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X_processed)[:, 1]
        elif hasattr(self.model, "decision_function"):
            df_vals = self.model.decision_function(X_processed)
            probs = 1 / (1 + np.exp(-df_vals))
        else:
            probs = self.model.predict(X_processed).astype(float)

        # 3. Decisione binaria con soglia
        is_malicious = probs >= self.threshold

        # 4. Suddivisione dei flussi conservando le informazioni originali per il 2° stadio
        output_df = raw_flows_df.copy()
        output_df["stage1_malicious_prob"] = probs
        output_df["stage1_prediction"] = np.where(is_malicious, "MALICIOUS", "BENIGN")


        if not preserve_metadata:
            network_meta = {
                "flow id", "flow_id", "source ip", "src ip", "source_ip", "src_ip",
                "destination ip", "dst ip", "destination_ip", "dst_ip",
                "timestamp", "time_stamp"
            }
            cols_to_drop = [c for c in output_df.columns if c.strip().lower() in network_meta]
            output_df = output_df.drop(columns=cols_to_drop)

        benign_flows = output_df[~is_malicious].copy()
        malicious_flows = output_df[is_malicious].copy()

        elapsed = time.perf_counter() - t0
        throughput = len(raw_flows_df) / elapsed if elapsed > 0 else 0.0

        stats = {
            "total_flows": len(raw_flows_df),
            "benign_count": len(benign_flows),
            "malicious_count": len(malicious_flows),
            "benign_percentage": (len(benign_flows) / len(raw_flows_df)) * 100,
            "malicious_forwarded_percentage": (len(malicious_flows) / len(raw_flows_df)) * 100,
            "decision_threshold": self.threshold,
            "model_used": self.model_name,
            "elapsed_seconds": elapsed,
            "throughput_flows_sec": throughput
        }

        logger.info(
            f"Filtro Stadio 1 completato in {elapsed:.4f}s: "
            f"{stats['benign_count']} flussi benigni filtrati ({stats['benign_percentage']:.1f}%), "
            f"{stats['malicious_count']} flussi malevoli inoltrati al 2° stadio CNN ({stats['malicious_forwarded_percentage']:.1f}%)"
        )

        return {
            "benign_flows": benign_flows,
            "stage2_malicious_flows": malicious_flows,
            "summary_stats": stats
        }



    def filter_preprocessed(
        self,
        X_processed: pd.DataFrame,
        y_multiclass: Optional[Union[pd.Series, np.ndarray]] = None,
        y_binary: Optional[Union[pd.Series, np.ndarray]] = None
    ) -> Dict[str, Any]:
        """
        Versione per test offline su dati GIÀ preprocessati da FlowDataPreprocessor
        (es. splits["X_test"]). Evita il doppio scaling e conserva la tipologia
        di attacco per la valutazione del 2° stadio (CNN).
        """
        t0 = time.perf_counter()
        if X_processed.empty:
            return {
                "benign_flows": pd.DataFrame(),
                "stage2_malicious_flows": pd.DataFrame(),
                "y_stage2_multiclass": pd.Series(dtype=object),
                "summary_stats": {"total_flows": 0, "benign_count": 0, "malicious_count": 0}
            }

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X_processed)[:, 1]
        elif hasattr(self.model, "decision_function"):
            df_vals = self.model.decision_function(X_processed)
            probs = 1 / (1 + np.exp(-df_vals))
        else:
            probs = self.model.predict(X_processed).astype(float)

        is_malicious = probs >= self.threshold

        benign_flows = X_processed[~is_malicious].copy()
        malicious_flows = X_processed[is_malicious].copy()

        result: Dict[str, Any] = {
            "benign_flows": benign_flows,
            "stage2_malicious_flows": malicious_flows,
            "stage2_malicious_probs": probs[is_malicious],
            "summary_stats": {
                "total_flows": len(X_processed),
                "benign_count": len(benign_flows),
                "malicious_count": len(malicious_flows),
                "elapsed_seconds": time.perf_counter() - t0
            }
        }

        if y_multiclass is not None:
            y_mc_series = pd.Series(y_multiclass, index=X_processed.index)
            result["y_stage2_multiclass"] = y_mc_series[is_malicious].copy()

        if y_binary is not None:
            y_bin_series = pd.Series(y_binary, index=X_processed.index)
            result["y_stage2_binary"] = y_bin_series[is_malicious].copy()

        return result

    def export_for_stage2_cnn(
        self,
        malicious_flows: pd.DataFrame,
        output_path: str,
        format: str = "csv"
    ) -> str:
        """
        Esporta i flussi malevoli intercettati nel formato prescelto (CSV, Parquet o Pickle)
        in modo che la CNN del Secondo Stadio possa caricarli direttamente.
        """
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        if format.lower() == "csv":
            malicious_flows.to_csv(output_path, index=False)
        elif format.lower() == "parquet":
            malicious_flows.to_parquet(output_path, index=False)
        elif format.lower() in ["pkl", "pickle"]:
            malicious_flows.to_pickle(output_path)
        else:
            raise ValueError(f"Formato non supportato: {format}. Usa 'csv', 'parquet' o 'pickle'.")

        logger.info(f"Esportati {len(malicious_flows)} flussi per la CNN in: {output_path}")
        return output_path

    def save(self, filepath: str) -> None:
        """Salva l'intero bundle del filtro (modello + preprocessor + configurazione)."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        bundle = {
            "model": self.model,
            "preprocessor": self.preprocessor,
            "model_name": self.model_name,
            "threshold": self.threshold,
            "config": self.config
        }
        joblib.dump(bundle, filepath)
        logger.info(f"Filtro a cascata salvato con successo in {filepath}")

    @classmethod
    def load(cls, filepath: str) -> "CascadeFilter":
        """Carica il filtro completo pronto all'uso da file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File filtro non trovato: {filepath}")
        bundle = joblib.load(filepath)
        filter_instance = cls(
            model=bundle["model"],
            preprocessor=bundle["preprocessor"],
            model_name=bundle.get("model_name", "LoadedModel"),
            threshold=bundle.get("threshold", 0.4),
            config=bundle.get("config", Stage1Config())
        )
        logger.info(
            f"Filtro a cascata caricato con successo (Modello: {filter_instance.model_name}, "
            f"Soglia: {filter_instance.threshold})"
        )
        return filter_instance
