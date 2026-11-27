"""
Classe Dedicata alla Trasformazione DeepInsight (Tabellare -> Immagini 2D).
Riceve esclusivamente matrici numeriche già pulite e filtrate (senza fare preprocessing CSV/label)
e le converte in immagini tramite pyDeepInsight (Norm2Scaler + ImageTransformer).
"""

import os
import logging
from typing import Optional
import numpy as np
import joblib

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA, KernelPCA

from pyDeepInsight import ImageTransformer
from pyDeepInsight.utils import Norm2Scaler

from .config import Stage2Config

logger = logging.getLogger("DeepInsightConverter")


class DeepInsightConverter:
    """
    Wrapper puro per l'algoritmo DeepInsight (alok-ai-lab/pyDeepInsight).
    Responsabilità unica:
    - Normalizzazione in [0, 1] tramite Norm2Scaler (con shift non-negativo di sicurezza).
    - Proiezione 2D delle feature tramite ImageTransformer (t-SNE, PCA o KPCA).
    - Conversione di vettori numerici (N, F) in tensori immagine PyTorch (N, 3, H, W).
    """

    def __init__(self, config: Optional[Stage2Config] = None):
        self.config = config or Stage2Config()
        self.feature_mins: Optional[np.ndarray] = None
        self.active_feature_mask: Optional[np.ndarray] = None
        self.scaler: Optional[Norm2Scaler] = None
        self.image_transformer: Optional[ImageTransformer] = None
        self.is_fitted: bool = False

    def _build_feature_extractor(self, n_features: int):
        """Costruisce l'estrattore 2D adattando la perplexity al numero di feature."""
        ext_type = self.config.FEATURE_EXTRACTOR.strip().lower()
        if ext_type == "tsne":
            safe_perplexity = min(self.config.TSNE_PERPLEXITY, max(5.0, (n_features - 1) / 3.0))
            return TSNE(
                n_components=2,
                metric=self.config.TSNE_METRIC,
                perplexity=safe_perplexity,
                random_state=self.config.RANDOM_STATE,
                init="pca" if n_features >= 2 else "random",
                learning_rate="auto"
            )
        elif ext_type == "pca":
            return PCA(n_components=2, random_state=self.config.RANDOM_STATE)
        elif ext_type == "kpca":
            return KernelPCA(n_components=2, kernel="rbf", random_state=self.config.RANDOM_STATE)
        else:
            raise ValueError(f"Feature extractor '{self.config.FEATURE_EXTRACTOR}' non supportato.")

    def _scale(self, X: np.ndarray, fit_mode: bool = False) -> np.ndarray:
        """Applica shift non-negativo + Norm2Scaler su matrice numerica già pulita."""
        if fit_mode:
            self.feature_mins = np.min(X, axis=0)
            X_shifted = np.maximum(X - self.feature_mins, 0.0)
            self.scaler = Norm2Scaler()
            X_scaled = self.scaler.fit_transform(X_shifted)
        else:
            X_shifted = np.maximum(X - self.feature_mins, 0.0)
            X_scaled = self.scaler.transform(X_shifted)

        return np.clip(np.nan_to_num(X_scaled, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)

    def fit(self, X_train: np.ndarray) -> "DeepInsightConverter":
        """
        Fitta Norm2Scaler e ImageTransformer sulla matrice numerica di training (N, F).
        """
        X_scaled = self._scale(X_train, fit_mode=True)

        # Esclude eventuali colonne degenerate con varianza/norma nulla dopo lo scaling
        valid_mask = (np.std(X_scaled, axis=0) > 1e-12) & (np.linalg.norm(X_scaled, axis=0) > 1e-12)
        self.active_feature_mask = valid_mask
        if not np.all(valid_mask):
            X_scaled = self._scale(X_train[:, valid_mask], fit_mode=True)

        n_features = X_scaled.shape[1]
        extractor = self._build_feature_extractor(n_features)

        logger.info(
            f"Fitting pyDeepInsight ImageTransformer su {n_features} feature "
            f"(extractor={self.config.FEATURE_EXTRACTOR}, pixels={self.config.IMAGE_SIZE}, "
            f"discretization={self.config.DISCRETIZATION})..."
        )

        self.image_transformer = ImageTransformer(
            feature_extractor=extractor,
            pixels=self.config.IMAGE_SIZE,
            discretization=self.config.DISCRETIZATION
        )
        self.image_transformer.fit(X_scaled)
        self.is_fitted = True
        logger.info("DeepInsightConverter fittato con successo!")
        return self

    def transform(self, X: np.ndarray, batch_size: int = 2048) -> np.ndarray:
        """
        Trasforma una matrice numerica pulita (N, F) in tensori immagine PyTorch (N, 3, H, W) float32.
        """
        if not self.is_fitted:
            raise RuntimeError("DeepInsightConverter deve essere fittato prima di chiamare transform!")

        if X.shape[0] == 0:
            h, w = self.config.IMAGE_SIZE
            return np.empty((0, 3, h, w), dtype=np.float32)

        if self.active_feature_mask is not None and not np.all(self.active_feature_mask):
            X = X[:, self.active_feature_mask]

        X_scaled = self._scale(X, fit_mode=False)

        n_samples = X_scaled.shape[0]
        img_batches = []
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            imgs_hwc = self.image_transformer.transform(X_scaled[start:end])
            if imgs_hwc.ndim == 3:
                imgs_hwc = np.repeat(imgs_hwc[..., np.newaxis], 3, axis=-1)
            imgs_chw = np.transpose(imgs_hwc, (0, 3, 1, 2)).astype(np.float32)
            img_batches.append(imgs_chw)

        return np.concatenate(img_batches, axis=0)

    def fit_transform(self, X_train: np.ndarray, batch_size: int = 2048) -> np.ndarray:
        """Fitta e trasforma in un unico passaggio."""
        return self.fit(X_train).transform(X_train, batch_size=batch_size)

    def save_feature_density_plot(self, output_path: str) -> None:
        """Salva una visualizzazione della mappa di densità 2D generata da DeepInsight."""
        if not self.is_fitted:
            raise RuntimeError("DeepInsightConverter deve essere fittato prima di plottare!")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fdm = self.image_transformer.feature_density_matrix()
        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(fdm, cmap="viridis")
        ax.set_title(f"DeepInsight Feature Density Matrix ({self.config.IMAGE_SIZE[0]}x{self.config.IMAGE_SIZE[1]})")
        plt.colorbar(im, ax=ax, label="Numero feature mappate per pixel")
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close(fig)
        logger.info(f"Mappa di densità DeepInsight salvata in: {output_path}")

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        joblib.dump(self, filepath)
        logger.info(f"DeepInsightConverter salvato in {filepath}")

    @classmethod
    def load(cls, filepath: str) -> "DeepInsightConverter":
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File non trovato: {filepath}")
        return joblib.load(filepath)
