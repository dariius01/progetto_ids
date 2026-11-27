"""
Modulo di Preprocessing e Pulizia dei Dati di Flusso di Rete
Specifico per dataset CSE-CIC-IDS2018 e output di traffico aziendale CICFlowMeter.
"""

import os
import glob
import logging
from typing import Tuple, List, Optional, Union, Dict, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler
import joblib

from .config import Stage1Config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FlowDataPreprocessor")


class FlowDataPreprocessor:
    """
    Gestisce il caricamento, la pulizia, l'armonizzazione e la trasformazione
    dei flussi di rete generati da CICFlowMeter o presenti in CIC-IDS2018.
    """

    def __init__(self, config: Optional[Stage1Config] = None):
        self.config = config or Stage1Config()
        self.scaler = None
        self.feature_columns: List[str] = []
        self.median_impute_values: Dict[str, float] = {}
        self.constant_columns_dropped: List[str] = []
        self.is_fitted: bool = False

    def _normalize_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Rimuove spazi bianchi iniziali/finali, converte in minuscolo e
        mappa gli alias noti tra diverse versioni di CICFlowMeter / CIC-IDS2018.
        """
        clean_cols = {}
        for col in df.columns:
            cleaned = str(col).strip()
            # Mappa alias se presente
            cleaned_lower = cleaned.lower()
            if cleaned_lower in self.config.COLUMN_ALIASES:
                clean_cols[col] = self.config.COLUMN_ALIASES[cleaned_lower]
            else:
                clean_cols[col] = cleaned
        
        df = df.rename(columns=clean_cols)
        # Rinomina anche eventuali colonne con spazi residui
        df.columns = [c.strip() for c in df.columns]
        return df

    def _find_label_column(self, df: pd.DataFrame) -> Optional[str]:
        """Individua la colonna target delle label nel DataFrame."""
        for candidate in self.config.LABEL_COLUMN_NAMES:
            for col in df.columns:
                if col.strip().lower() == candidate.lower():
                    return col
        return None

    def _find_column_case_insensitive(self, df: pd.DataFrame, target_name: str) -> Optional[str]:
        """Cerca una colonna nel DataFrame ignorando maiuscole/minuscole e spazi."""
        target_lower = target_name.strip().lower()
        for col in df.columns:
            if col.strip().lower() == target_lower:
                return col
        return None

    def clean_raw_flow_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Pulisce i dati grezzi da valori infiniti, NaN, tipi errati e stringhe anomale.
        """
        df = df.copy()
        df = self._normalize_column_names(df)

        # Rimpiazza sia le stringhe che i valori float np.inf / -np.inf
        df.replace(
            ["Infinity", "inf", "Inf", "-Infinity", "-inf", "-Inf", np.inf, -np.inf],
            np.nan,
            inplace=True
        )

        return df

    def extract_binary_labels(self, y_raw: pd.Series) -> Tuple[np.ndarray, pd.Series]:
        """
        Converte le label multi-classe in label binarie:
        0 = Benigno
        1 = Malevolo (qualsiasi tipo di attacco)
        Ritorna anche le label originali per consentire la verifica nel 2° stadio (CNN).
        """
        benign_set = {str(b).strip().lower() for b in self.config.BENIGN_LABELS}
        
        # Mappatura: 0 se benigno, 1 se malevolo
        is_benign = y_raw.astype(str).str.strip().str.lower().isin(benign_set)
        y_binary = np.where(is_benign, 0, 1).astype(int)
        
        return y_binary, y_raw

    def fit(self, df: pd.DataFrame) -> "FlowDataPreprocessor":
            """
            Identifica le feature rilevanti, calcola i valori per l'imputazione
            secondo la strategia configurata e calibra lo scaler sui dati di addestramento.
            """
            df_clean = self.clean_raw_flow_data(df)
            label_col = self._find_label_column(df_clean)

            # Esclude colonne di label e metadati (IP, timestamp, id)
            meta_cols_lower = {m.lower() for m in self.config.METADATA_COLUMNS}
            drop_cols = []
            
            if label_col:
                drop_cols.append(label_col)

            for col in df_clean.columns:
                if col.strip().lower() in meta_cols_lower:
                    drop_cols.append(col)

            features_df = df_clean.drop(columns=drop_cols, errors="ignore")

            # Seleziona solo colonne numeriche
            numeric_cols = []
            for col in features_df.columns:
                # Forza la conversione a float
                try:
                    converted = pd.to_numeric(features_df[col], errors="coerce")
                    if not converted.isna().all():
                        numeric_cols.append(col)
                        features_df[col] = converted
                except Exception:
                    continue

            features_df = features_df[numeric_cols]

            # Rileva e rimuove colonne con varianza zero (costanti)
            stds = features_df.std(skipna=True)
            constant_cols = stds[stds == 0].index.tolist()
            self.constant_columns_dropped = constant_cols
            
            valid_features = [c for c in numeric_cols if c not in constant_cols]
            features_df = features_df[valid_features].copy()

            # Calcola i valori per imputare NaN/inf secondo IMPUTE_STRATEGY
            strategy = getattr(self.config, "IMPUTE_STRATEGY", "median").lower()
            self.median_impute_values = {}
            for col in valid_features:
                if strategy == "mean":
                    val = features_df[col].mean(skipna=True)
                elif strategy == "zero":
                    val = 0.0
                else:  # default: "median"
                    val = features_df[col].median(skipna=True)

                self.median_impute_values[col] = float(val if not np.isnan(val) else 0.0)

            # Imputa valori mancanti
            for col, impute_val in self.median_impute_values.items():
                features_df[col] = features_df[col].fillna(impute_val)

            # Configura lo Scaler
            if self.config.SCALER_TYPE == "robust":
                self.scaler = RobustScaler()
            elif self.config.SCALER_TYPE == "standard":
                self.scaler = StandardScaler()
            elif self.config.SCALER_TYPE == "minmax":
                self.scaler = MinMaxScaler()
            else:
                self.scaler = None

            if self.scaler is not None:
                self.scaler.fit(features_df)

            self.feature_columns = valid_features
            self.is_fitted = True
            logger.info(f"Preprocessor addestrato con successo su {len(self.feature_columns)} feature.")
            if constant_cols:
                logger.info(f"Scartate {len(constant_cols)} feature a varianza nulla: {constant_cols[:5]}...")

            return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
            """
            Trasforma un DataFrame grezzo applicando la pipeline salvata (allineamento colonne,
            imputazione, scalatura).
            """
            if not self.is_fitted:
                raise RuntimeError("Il preprocessor deve essere fittato prima di chiamare transform!")

            df_clean = self.clean_raw_flow_data(df)
            
            # Raccoglie le colonne in un dizionario per evitare frammentazione del DataFrame
            cols_data: Dict[str, Union[pd.Series, float]] = {}
            
            for col in self.feature_columns:
                impute_val = self.median_impute_values.get(col, 0.0)
                if col in df_clean.columns:
                    series = pd.to_numeric(df_clean[col], errors="coerce")
                    cols_data[col] = series.fillna(impute_val)
                else:
                    # Se manca una feature, usa il valore di imputazione costante sull'intero indice
                    cols_data[col] = impute_val

            transformed_df = pd.DataFrame(cols_data, index=df_clean.index)

            if self.scaler is not None:
                scaled_values = self.scaler.transform(transformed_df)
                transformed_df = pd.DataFrame(
                    scaled_values,
                    columns=self.feature_columns,
                    index=df_clean.index
                )

            return transformed_df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fitta ed esegue la trasformazione in un unico passaggio."""
        return self.fit(df).transform(df)

    def prepare_dataset_splits(
        self,
        df: pd.DataFrame,
        test_size: Optional[float] = None,
        val_size: Optional[float] = None,
        stratify: bool = True
    ) -> Dict[str, Any]:
        """
        Prepara i dataset di Training, Validazione e Test partendo da un DataFrame completo.
        Restituisce dizionario con feature scalate, target binario e label multi-classe per la Fase 2.
        """
        t_size = test_size if test_size is not None else self.config.TEST_SIZE
        v_size = val_size if val_size is not None else self.config.VAL_SIZE
        
        df_clean = self.clean_raw_flow_data(df)
        label_col = self._find_label_column(df_clean)
        
        if label_col is None:
            raise ValueError(f"Colonna label non trovata! Colonne presenti: {list(df_clean.columns)}")

        y_raw = df_clean[label_col].copy()
        y_binary, _ = self.extract_binary_labels(y_raw)

        # Recupera Attack_Category (o Label originale) per la Fase 2
        multiclass_col = self._find_column_case_insensitive(df_clean, "Attack_Category")
        if multiclass_col is None:
            multiclass_col = self._find_column_case_insensitive(df_clean, "Label")
        
        y_multiclass = df_clean[multiclass_col].copy() if multiclass_col else y_raw.copy()

        # Stratificazione multi-classe per preservare le classi rare (es. Web_Attacks)
        if stratify:
            strat_multiclass = y_multiclass.astype(str).to_numpy()
            _, counts = np.unique(strat_multiclass, return_counts=True)
            if len(counts) > 1 and counts.min() >= 5:
                strat_target = strat_multiclass
            else:
                logger.warning("Alcune classi hanno meno di 5 campioni: fallback su stratificazione binaria.")
                strat_target = y_binary
        else:
            strat_target = None

        indices = np.arange(len(df_clean))
        train_idx, test_idx = train_test_split(
            indices,
            test_size=t_size,
            random_state=self.config.RANDOM_STATE,
            stratify=strat_target
        )

        # Se val_size > 0, estrai validation set dal training set
        if v_size > 0:
            val_relative = v_size / (1.0 - t_size)
            if strat_target is not None:
                candidate_strat = strat_target[train_idx]
                _, train_counts = np.unique(candidate_strat, return_counts=True)
                train_strat = candidate_strat if train_counts.min() >= 2 else y_binary[train_idx]
            else:
                train_strat = None

            train_idx, val_idx = train_test_split(
                train_idx,
                test_size=val_relative,
                random_state=self.config.RANDOM_STATE,
                stratify=train_strat
            )
        else:
            val_idx = np.array([], dtype=int)

        # Fit preprocessor strictly on training data
        train_df = df_clean.iloc[train_idx]
        self.fit(train_df)

        # Transform splits
        X_train = self.transform(train_df)
        y_train = y_binary[train_idx]
        y_train_raw = y_raw.iloc[train_idx]
        y_train_multiclass = y_multiclass.iloc[train_idx]

        X_test = self.transform(df_clean.iloc[test_idx])
        y_test = y_binary[test_idx]
        y_test_raw = y_raw.iloc[test_idx]
        y_test_multiclass = y_multiclass.iloc[test_idx]

        splits = {
            "X_train": X_train,
            "y_train": y_train,
            "y_train_raw": y_train_raw,
            "y_train_multiclass": y_train_multiclass,
            "X_test": X_test,
            "y_test": y_test,
            "y_test_raw": y_test_raw,
            "y_test_multiclass": y_test_multiclass,
            "feature_names": self.feature_columns
        }

        if len(val_idx) > 0:
            splits["X_val"] = self.transform(df_clean.iloc[val_idx])
            splits["y_val"] = y_binary[val_idx]
            splits["y_val_raw"] = y_raw.iloc[val_idx]
            splits["y_val_multiclass"] = y_multiclass.iloc[val_idx]

        logger.info(
            f"Suddivisione completata: Train={len(train_idx)}, "
            f"Val={len(val_idx)}, Test={len(test_idx)}"
        )
        logger.info(
            f"Distribuzione Train: Benigni={np.sum(y_train==0)}, Malevoli={np.sum(y_train==1)}"
        )

        return splits

    def load_and_merge_csv(self, file_path_pattern: str, sample_frac: Optional[float] = None) -> pd.DataFrame:
        """
        Carica uno o più file CSV (supporta glob es. 'dataset/*.csv').
        Opzionalmente effettua un subsampling per dataset molto grandi.
        """
        files = glob.glob(file_path_pattern)
        if not files:
            # Prova file singolo diretto
            if os.path.isfile(file_path_pattern):
                files = [file_path_pattern]
            else:
                raise FileNotFoundError(f"Nessun file trovato per il path: {file_path_pattern}")

        logger.info(f"Caricamento di {len(files)} file CSV...")
        dfs = []
        for f in files:
            logger.info(f"Lettura file: {os.path.basename(f)}")
            try:
                sub_df = pd.read_csv(f, low_memory=False)
                if sample_frac and 0 < sample_frac < 1.0:
                    sub_df = sub_df.sample(frac=sample_frac, random_state=self.config.RANDOM_STATE)
                dfs.append(sub_df)
            except Exception as e:
                logger.error(f"Errore nella lettura di {f}: {e}")

        if not dfs:
            raise ValueError("Nessun dato caricato con successo.")

        merged_df = pd.concat(dfs, ignore_index=True)
        logger.info(f"Dataset caricato: {merged_df.shape[0]} righe, {merged_df.shape[1]} colonne.")
        return merged_df

    def save(self, filepath: str) -> None:
        """Salva lo stato del preprocessor su disco (joblib)."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        joblib.dump(self, filepath)
        logger.info(f"Preprocessor salvato con successo in {filepath}")

    @classmethod
    def load(cls, filepath: str) -> "FlowDataPreprocessor":
        """Carica un'istanza serializzata del preprocessor."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File preprocessor non trovato: {filepath}")
        loaded = joblib.load(filepath)
        logger.info(f"Preprocessor caricato con successo da {filepath}")
        return loaded
