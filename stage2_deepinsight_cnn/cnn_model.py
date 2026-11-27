"""
Architettura CNN (PyTorch) e Trainer per la Classificazione delle Immagini DeepInsight
generate dai flussi di rete dello Stadio 2.
"""

import os
import copy
import time
import logging
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

from .config import Stage2Config
from .deepinsight_converter import DeepInsightConverter

logger = logging.getLogger("DeepInsightCNN")


class DeepInsightCNN(nn.Module):
    """
    Wrapper attorno a torchvision.models.resnet18 per immagini DeepInsight 32x32.
    Usa la backbone standard (8x8) oppure l'adattamento small-input 16x16
    (conv1 3x3 stride=1 + maxpool) se adapt_small_input=True.
    """

    def __init__(
        self,
        num_classes: int,
        dropout_rate: float = 0.20,
        pretrained: bool = False,
        adapt_small_input: bool = False
    ):
        super().__init__()
        self.num_classes = num_classes
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)

        if adapt_small_input:
            self.backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            # Manteniamo maxpool per ottenere risoluzione 16x16 (4x piu dettaglio della baseline, 4x piu veloce del 32x32)

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class Stage2CNNTrainer:
    """
    Gestisce l'addestramento, la validazione, l'early stopping e l'inferenza
    della CNN sulle immagini generate da DeepInsightConverter.
    """

    def __init__(
        self,
        converter: DeepInsightConverter,
        num_classes: int,
        config: Optional[Stage2Config] = None
    ):
        self.config = config or Stage2Config()
        self.converter = converter
        self.num_classes = num_classes

        if self.config.DEVICE == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.config.DEVICE)

        adapt_small = getattr(self.config, "ADAPT_SMALL_INPUT_STRIDE", False)
        self.model = DeepInsightCNN(
            num_classes=num_classes,
            dropout_rate=self.config.DROPOUT_RATE,
            pretrained=self.config.PRETRAINED,
            adapt_small_input=adapt_small
        ).to(self.device)

        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_acc": [],
            "val_macro_f1": []
        }

    def _compute_class_weights(self, y_train: np.ndarray) -> Optional[torch.Tensor]:
        """Calcola pesi inversamente proporzionali alla frequenza per gestire classi rare."""
        if not self.config.USE_CLASS_WEIGHTS:
            return None

        counts = np.bincount(y_train, minlength=self.num_classes).astype(np.float32)
        counts = np.maximum(counts, 1.0)
        total = np.sum(counts)
        weights = total / (self.num_classes * counts)
        weights = np.clip(weights, 0.5, self.config.MAX_CLASS_WEIGHT)
        return torch.tensor(weights, dtype=torch.float32, device=self.device)

    def _iter_image_batches(
        self,
        X_scaled: np.ndarray,
        y: Optional[np.ndarray],
        batch_size: int,
        shuffle: bool = False,
        precomputed_images: Optional[np.ndarray] = None
    ):
        """Generatore di batch da immagini pre-calcolate o convertite al volo."""
        n_samples = len(X_scaled)
        indices = np.arange(n_samples)
        if shuffle:
            np.random.shuffle(indices)

        for start in range(0, n_samples, batch_size):
            batch_idx = indices[start:min(start + batch_size, n_samples)]
            if precomputed_images is not None:
                imgs = precomputed_images[batch_idx]
            else:
                imgs = self.converter.transform(X_scaled[batch_idx], batch_size=len(batch_idx))
            x_tensor = torch.from_numpy(imgs).to(self.device)
            if y is not None:
                y_tensor = torch.from_numpy(y[batch_idx]).long().to(self.device)
                yield x_tensor, y_tensor
            else:
                yield x_tensor

    def fit(
        self,
        X_train_scaled: np.ndarray,
        y_train: np.ndarray,
        X_val_scaled: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        checkpoint_dir: Optional[str] = None
    ) -> Dict[str, List[float]]:
        """Addestra la CNN con AdamW, CosineAnnealingLR ed Early Stopping."""
        from sklearn.metrics import f1_score, accuracy_score

        torch.manual_seed(self.config.RANDOM_STATE)
        np.random.seed(self.config.RANDOM_STATE)

        class_weights = self._compute_class_weights(y_train)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.LEARNING_RATE,
            weight_decay=self.config.WEIGHT_DECAY
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, self.config.EPOCHS)
        )

        pre_train = None
        pre_val = None
        if self.config.PRECOMPUTE_IMAGES:
            logger.info("Pre-computazione immagini DeepInsight per training e validazione...")
            pre_train = self.converter.transform(X_train_scaled)
            if X_val_scaled is not None:
                pre_val = self.converter.transform(X_val_scaled)

        best_val_metric = -1.0
        best_state = copy.deepcopy(self.model.state_dict())
        patience_counter = 0
        total_batches = (len(X_train_scaled) + self.config.BATCH_SIZE - 1) // self.config.BATCH_SIZE

        arch_name = (
            "ResNet-18 Small-Input (16x16, stride=1)"
            if getattr(self.config, "ADAPT_SMALL_INPUT_STRIDE", False)
            else "ResNet-18 Standard"
        )
        logger.info(
            f"Avvio training {arch_name} su device='{self.device}' | "
            f"Epoche={self.config.EPOCHS}, Batch={self.config.BATCH_SIZE}, "
            f"Campioni Train={len(X_train_scaled):,} ({total_batches} batch/epoca)"
        )

        for epoch in range(1, self.config.EPOCHS + 1):
            t0 = time.perf_counter()
            self.model.train()
            running_loss = 0.0
            total_train = 0

            for batch_idx, (x_batch, y_batch) in enumerate(
                self._iter_image_batches(
                    X_train_scaled, y_train, self.config.BATCH_SIZE, shuffle=True, precomputed_images=pre_train
                ),
                start=1
            ):
                optimizer.zero_grad()
                logits = self.model(x_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * len(y_batch)
                total_train += len(y_batch)

                if batch_idx % 100 == 0:
                    logger.info(
                        f"  Epoch {epoch:02d}/{self.config.EPOCHS:02d} | "
                        f"Batch {batch_idx}/{total_batches} ({time.perf_counter() - t0:.1f}s)"
                    )

            scheduler.step()
            train_loss = running_loss / max(1, total_train)
            self.history["train_loss"].append(train_loss)

            # Validazione
            if X_val_scaled is not None and y_val is not None and len(X_val_scaled) > 0:
                self.model.eval()
                val_loss_sum = 0.0
                val_preds = []
                with torch.no_grad():
                    for x_batch, y_batch in self._iter_image_batches(
                        X_val_scaled, y_val, self.config.BATCH_SIZE, shuffle=False, precomputed_images=pre_val
                    ):
                        logits = self.model(x_batch)
                        loss = criterion(logits, y_batch)
                        val_loss_sum += loss.item() * len(y_batch)
                        val_preds.append(torch.argmax(logits, dim=1).cpu().numpy())

                val_loss = val_loss_sum / len(X_val_scaled)
                val_preds_arr = np.concatenate(val_preds)
                val_acc = float(accuracy_score(y_val, val_preds_arr))
                val_macro_f1 = float(f1_score(y_val, val_preds_arr, average="macro", zero_division=0))

                self.history["val_loss"].append(val_loss)
                self.history["val_acc"].append(val_acc)
                self.history["val_macro_f1"].append(val_macro_f1)

                saved_mark = ""
                if val_macro_f1 > best_val_metric:
                    best_val_metric = val_macro_f1
                    best_state = copy.deepcopy(self.model.state_dict())
                    patience_counter = 0
                    saved_mark = " [*Best]"
                    if checkpoint_dir:
                        self.save(checkpoint_dir)
                else:
                    patience_counter += 1

                elapsed = time.perf_counter() - t0
                logger.info(
                    f"Epoch {epoch:02d}/{self.config.EPOCHS:02d} ({elapsed:.1f}s) | "
                    f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                    f"Val Acc: {val_acc*100:.2f}% | Val Macro-F1: {val_macro_f1:.4f}{saved_mark}"
                )

                if patience_counter >= self.config.EARLY_STOPPING_PATIENCE:
                    logger.info(f"Early stopping attivato all'epoca {epoch}.")
                    break
            else:
                elapsed = time.perf_counter() - t0
                logger.info(f"Epoch {epoch:02d}/{self.config.EPOCHS:02d} ({elapsed:.1f}s) | Train Loss: {train_loss:.4f}")
                best_state = copy.deepcopy(self.model.state_dict())

        self.model.load_state_dict(best_state)
        return self.history

    def predict_proba(self, X_scaled: np.ndarray, batch_size: Optional[int] = None) -> np.ndarray:
        """Restituisce le probabilità softmax per ciascuna classe su X_scaled."""
        bs = batch_size or self.config.BATCH_SIZE
        self.model.eval()
        probs_list = []
        with torch.no_grad():
            for x_batch in self._iter_image_batches(X_scaled, None, bs, shuffle=False):
                logits = self.model(x_batch)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                probs_list.append(probs)
        return np.concatenate(probs_list, axis=0) if probs_list else np.empty((0, self.num_classes))

    def predict(self, X_scaled: np.ndarray, batch_size: Optional[int] = None) -> np.ndarray:
        """Restituisce gli indici di classe predetti."""
        probs = self.predict_proba(X_scaled, batch_size=batch_size)
        return np.argmax(probs, axis=1)

    def save(self, model_dir: str) -> str:
        """Salva i pesi PyTorch, il converter DeepInsight e la configurazione."""
        os.makedirs(model_dir, exist_ok=True)
        weights_path = os.path.join(model_dir, "stage2_cnn_weights.pt")
        conv_path = os.path.join(model_dir, "stage2_deepinsight_converter.joblib")

        torch.save({
            "state_dict": self.model.state_dict(),
            "num_classes": self.num_classes,
            "config": self.config,
            "history": self.history
        }, weights_path)
        self.converter.save(conv_path)
        logger.info(f"Modello Stadio 2 salvato in: {model_dir}")
        return model_dir

    @classmethod
    def load(cls, model_dir: str, device: str = "auto") -> "Stage2CNNTrainer":
        """Carica un'istanza completa di Stage2CNNTrainer pronta per l'inferenza."""
        weights_path = os.path.join(model_dir, "stage2_cnn_weights.pt")
        conv_path = os.path.join(model_dir, "stage2_deepinsight_converter.joblib")

        converter = DeepInsightConverter.load(conv_path)
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
        config = checkpoint.get("config", Stage2Config())
        config.DEVICE = device

        trainer = cls(
            converter=converter,
            num_classes=checkpoint["num_classes"],
            config=config
        )
        try:
            trainer.model.load_state_dict(checkpoint["state_dict"])
        except RuntimeError:
            # Retrocompatibilità per checkpoint salvati prima del collegamento ADAPT_SMALL_INPUT_STRIDE
            config.ADAPT_SMALL_INPUT_STRIDE = False
            trainer = cls(
                converter=converter,
                num_classes=checkpoint["num_classes"],
                config=config
            )
            trainer.model.load_state_dict(checkpoint["state_dict"])

        trainer.history = checkpoint.get("history", {})
        trainer.model.eval()
        logger.info(f"Modello Stadio 2 caricato da: {model_dir}")
        return trainer