"""
Modulo di Preprocessing Dati Tabulari per lo Stadio 2.
Responsabilità:
1. Ricostruire l'esatto split 70/10/20 della Fase 1 tramite lo Stadio 1 congelato (zero data leakage).
2. Utilizzare le stesse 70 feature pulite dallo Stadio 1 (nessuna duplicazione di pulizia).
3. Ridurre il traffico benigno nel Training Set della CNN mantenendo tutti gli attacchi e i FP reali.
4. Filtrare Validation e Test tramite LightGBM (@ soglia 0.10) simulando la cascata reale.
"""

import os
import logging
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

from stage1_binary_filter.cascade_filter import CascadeFilter
from .config import Stage2Config

logger = logging.getLogger("Stage2DataPreprocessor")


class Stage2DataPreprocessor:
    """
    Prepara i dati tabulari puliti (N, 70) e le etichette multi-classe
    pronti per essere passati a DeepInsightConverter.
    """

    def __init__(
        self,
        config: Optional[Stage2Config] = None,
        benign_tn_keep_ratio: float = 0.15,
    ):
        self.config = config or Stage2Config()
        self.benign_tn_keep_ratio = benign_tn_keep_ratio
        self.feature_columns: List[str] = []
        self.label_encoder: LabelEncoder = LabelEncoder()
        self.stage1_preprocessor = None
        self.is_fitted: bool = False

    def _resolve_filter_path(self, stage1_filter_path: Optional[str]) -> str:
        if stage1_filter_path and os.path.exists(stage1_filter_path):
            return stage1_filter_path
        for candidate in self.config.DEFAULT_STAGE1_FILTER_PATHS:
            if os.path.exists(candidate):
                return candidate
        raise FileNotFoundError(
            "Nessun filtro dello Stadio 1 trovato. Specifica --stage1-filter."
        )

    def _resolve_label_encoder(self, raw_df: pd.DataFrame) -> LabelEncoder:
        for attr in ("attack_category_encoder", "multiclass_encoder", "label_encoder"):
            enc = getattr(self.stage1_preprocessor, attr, None)
            if enc is not None and hasattr(enc, "classes_"):
                return enc
        target_col = "Attack_Category" if "Attack_Category" in raw_df.columns else "Label"
        unique_names = sorted(raw_df[target_col].astype(str).str.strip().unique().tolist())
        le = LabelEncoder()
        le.fit(unique_names)
        return le

    def prepare_stage2_splits(
        self,
        dataset_path: Optional[str] = None,
        stage1_filter_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Carica il dataset, ricostruisce lo split 70/10/20 della Fase 1 senza leakage,
        riduce il traffico benigno in Train e filtra Val/Test con LightGBM.
        """
        ds_path = dataset_path or self.config.DEFAULT_DATASET_PATH
        if not os.path.exists(ds_path):
            raise FileNotFoundError(f"Dataset non trovato: {ds_path}")

        filter_path = self._resolve_filter_path(stage1_filter_path)
        logger.info(f"Caricamento filtro Stadio 1 da: {filter_path}")
        stage1_filter = CascadeFilter.load(filter_path)
        self.stage1_preprocessor = stage1_filter.preprocessor
        self.feature_columns = list(self.stage1_preprocessor.feature_columns)

        logger.info(f"Caricamento dataset e ricostruzione split Fase 1: {ds_path}")
        if hasattr(self.stage1_preprocessor, "load_and_merge_csv"):
            raw_df = self.stage1_preprocessor.load_and_merge_csv(ds_path)
        else:
            raw_df = pd.read_csv(ds_path, low_memory=False)

        s1_splits = self.stage1_preprocessor.prepare_dataset_splits(raw_df)
        self.label_encoder = self._resolve_label_encoder(raw_df)
        self.is_fitted = True

        X_train_df: pd.DataFrame = s1_splits["X_train"]
        X_val_df: pd.DataFrame = s1_splits["X_val"]
        X_test_df: pd.DataFrame = s1_splits["X_test"]

        y_train_bin = np.asarray(s1_splits["y_train"], dtype=np.int64)
        y_val_bin = np.asarray(s1_splits["y_val"], dtype=np.int64)
        y_test_bin = np.asarray(s1_splits["y_test"], dtype=np.int64)

        y_train_multi = self.label_encoder.transform(
            pd.Series(s1_splits["y_train_multiclass"]).astype(str).str.strip().values
        ).astype(np.int64)
        y_val_multi = self.label_encoder.transform(
            pd.Series(s1_splits["y_val_multiclass"]).astype(str).str.strip().values
        ).astype(np.int64)
        y_test_multi = self.label_encoder.transform(
            pd.Series(s1_splits["y_test_multiclass"]).astype(str).str.strip().values
        ).astype(np.int64)

        # 1. Training Set Stadio 2: 100% attacchi + 100% FP di LightGBM + quota ridotta di TN Benign
        rng = np.random.default_rng(self.config.RANDOM_STATE)
        train_probs = stage1_filter.model.predict_proba(X_train_df)[:, 1]
        train_passed = train_probs >= stage1_filter.threshold

        attack_idx = np.where(y_train_bin == 1)[0]
        fp_benign_idx = np.where((y_train_bin == 0) & train_passed)[0]
        tn_benign_idx = np.where((y_train_bin == 0) & (~train_passed))[0]

        n_tn_keep = int(len(tn_benign_idx) * self.benign_tn_keep_ratio)
        sampled_tn_idx = rng.choice(tn_benign_idx, size=n_tn_keep, replace=False)

        s2_train_idx = np.concatenate([attack_idx, fp_benign_idx, sampled_tn_idx])
        rng.shuffle(s2_train_idx)

        X_train = X_train_df.to_numpy(dtype=np.float64)[s2_train_idx]
        y_train = y_train_multi[s2_train_idx]

        # 2. Validation e Test: SOLO i flussi realmente inoltrati dallo Stadio 1
        val_probs = stage1_filter.model.predict_proba(X_val_df)[:, 1]
        val_passed = val_probs >= stage1_filter.threshold
        X_val = X_val_df.to_numpy(dtype=np.float64)[val_passed]
        y_val = y_val_multi[val_passed]

        test_probs = stage1_filter.model.predict_proba(X_test_df)[:, 1]
        test_passed = test_probs >= stage1_filter.threshold
        X_test = X_test_df.to_numpy(dtype=np.float64)[test_passed]
        y_test = y_test_multi[test_passed]

        benign_s2_count = len(fp_benign_idx) + n_tn_keep
        logger.info(
            f"Split Stadio 2 pronti (zero leakage) -> Train: {len(y_train):,} "
            f"(Attacchi: {len(attack_idx):,}, Benigni ridotti: {benign_s2_count:,}), "
            f"Val inoltrati: {len(y_val):,}, Test inoltrati: {len(y_test):,}"
        )

        return {
            "X_train": X_train,
            "y_train": y_train,
            "X_val": X_val,
            "y_val": y_val,
            "X_test": X_test,
            "y_test": y_test,
            "X_test_full_df": X_test_df,
            "y_test_full_multi": y_test_multi,
            "y_test_full_bin": y_test_bin,
            "class_names": list(self.label_encoder.classes_),
            "feature_names": self.feature_columns,
        }

    def transform_features(self, df: pd.DataFrame) -> np.ndarray:
        """Converte un DataFrame grezzo nelle 70 feature numeriche usando il preprocessor della Fase 1."""
        if self.stage1_preprocessor is None:
            raise RuntimeError("Stage2DataPreprocessor non inizializzato.")
        return np.asarray(self.stage1_preprocessor.transform(df), dtype=np.float64)

    def transform_raw_df(self, df: pd.DataFrame) -> np.ndarray:
        return self.transform_features(df)

    def decode_labels(self, y_indices: np.ndarray) -> np.ndarray:
        return self.label_encoder.inverse_transform(y_indices)

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        joblib.dump(self, filepath)
        logger.info(f"Stage2DataPreprocessor salvato in {filepath}")

    @classmethod
    def load(cls, filepath: str) -> "Stage2DataPreprocessor":
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File non trovato: {filepath}")
        return joblib.load(filepath)