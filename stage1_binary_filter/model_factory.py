"""
Factory e Wrapper per i Modelli di Machine Learning del Primo Stadio:
1. Decision Tree
2. Random Forest
3. Extra Trees
4. XGBoost
5. LightGBM
"""

import logging
from typing import Dict, Any, Optional

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

from .config import Stage1Config

logger = logging.getLogger("Stage1ModelFactory")


class Stage1ModelFactory:
    """
    Factory per istanziare, configurare e gestire i 5 algoritmi di Machine Learning
    richiesti per la fase di filtraggio del traffico benigno/malevolo.
    """

    SUPPORTED_MODELS = [
        "DecisionTree",
        "RandomForest",
        "ExtraTrees",
        "XGBoost",
        "LightGBM"
    ]

    def __init__(self, config: Optional[Stage1Config] = None):
        self.config = config or Stage1Config()

    def build_decision_tree(self, **kwargs) -> DecisionTreeClassifier:
        """Crea un classificatore Decision Tree ottimizzato per flussi di rete."""
        params = dict(self.config.MODEL_HYPERPARAMS.get("DecisionTree", {}))
        params.update(kwargs)
        return DecisionTreeClassifier(**params)

    def build_random_forest(self, **kwargs) -> RandomForestClassifier:
        """Crea un ensemble Random Forest per robustezza e resistenza all'overfitting."""
        params = dict(self.config.MODEL_HYPERPARAMS.get("RandomForest", {}))
        params.update(kwargs)
        return RandomForestClassifier(**params)

    def build_extra_trees(self, **kwargs) -> ExtraTreesClassifier:
        """Crea un classificatore Extra Trees (Extremely Randomized Trees) ad altissima velocità."""
        params = dict(self.config.MODEL_HYPERPARAMS.get("ExtraTrees", {}))
        params.update(kwargs)
        return ExtraTreesClassifier(**params)

    def build_xgboost(self, **kwargs):
        """Crea un classificatore XGBoost con istogrammi veloci per dati tabulari."""
        try:
            import xgboost as xgb
        except ImportError:
            raise ImportError(
                "XGBoost non è installato. Installalo con: pip install xgboost"
            )
        params = dict(self.config.MODEL_HYPERPARAMS.get("XGBoost", {}))
        params.update(kwargs)
        return xgb.XGBClassifier(**params)

    def build_lightgbm(self, **kwargs):
        """Crea un classificatore LightGBM con suddivisione leaf-wise ad alte prestazioni."""
        try:
            import lightgbm as lgb
        except ImportError:
            raise ImportError(
                "LightGBM non è installato. Installalo con: pip install lightgbm"
            )
        params = dict(self.config.MODEL_HYPERPARAMS.get("LightGBM", {}))
        params.update(kwargs)
        return lgb.LGBMClassifier(**params)

    def get_model(self, model_name: str, **kwargs) -> Any:
        """
        Restituisce un'istanza del modello specificato.
        Accetta nomi case-insensitive (es. 'decisiontree', 'rf', 'xgboost', ecc.).
        """
        name_clean = model_name.strip().lower()

        if name_clean in ["decisiontree", "decision_tree", "dt"]:
            return self.build_decision_tree(**kwargs)
        elif name_clean in ["randomforest", "random_forest", "rf"]:
            return self.build_random_forest(**kwargs)
        elif name_clean in ["extratrees", "extra_trees", "et"]:
            return self.build_extra_trees(**kwargs)
        elif name_clean in ["xgboost", "xgb"]:
            return self.build_xgboost(**kwargs)
        elif name_clean in ["lightgbm", "lgbm", "lgb"]:
            return self.build_lightgbm(**kwargs)
        else:
            raise ValueError(
                f"Modello '{model_name}' non supportato. Modelli disponibili: {self.SUPPORTED_MODELS}"
            )

    def get_all_models(self, overrides: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Istanziatore di tutti i 5 modelli per il benchmark comparativo.
        Ritorna un dizionario: {nome_modello: istanza_modello}.
        Se una libreria esterna non è installata, registra un warning e prosegue con gli altri.
        """
        overrides = overrides or {}
        models = {}

        # 1. Decision Tree
        dt_kwargs = overrides.get("DecisionTree", {})
        models["DecisionTree"] = self.build_decision_tree(**dt_kwargs)

        # 2. Random Forest
        rf_kwargs = overrides.get("RandomForest", {})
        models["RandomForest"] = self.build_random_forest(**rf_kwargs)

        # 3. Extra Trees
        et_kwargs = overrides.get("ExtraTrees", {})
        models["ExtraTrees"] = self.build_extra_trees(**et_kwargs)

        # 4. XGBoost
        xgb_kwargs = overrides.get("XGBoost", {})
        try:
            models["XGBoost"] = self.build_xgboost(**xgb_kwargs)
        except ImportError as e:
            logger.warning(f"Salto XGBoost: {e}")

        # 5. LightGBM
        lgb_kwargs = overrides.get("LightGBM", {})
        try:
            models["LightGBM"] = self.build_lightgbm(**lgb_kwargs)
        except ImportError as e:
            logger.warning(f"Salto LightGBM: {e}")

        return models
