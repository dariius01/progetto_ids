"""
Script CLI Principale per l'Addestramento e Valutazione dello Stadio 2 (DeepInsight + CNN).
Workflow modulare:
1. Stage2DataPreprocessor: ricostruisce lo split della Fase 1 senza leakage, riduce i benigni in Train e filtra Val/Test.
2. DeepInsightConverter: fitta pyDeepInsight (Norm2Scaler + ImageTransformer) sulle 70 feature pulite di Train.
3. Stage2CNNTrainer: addestra MobileNetV3-Small sulle immagini 2D generate da DeepInsight.
4. Stage2Evaluator: valuta e salva metriche, report e matrice di confusione.
"""

import os
import argparse
import logging
from typing import Optional

from .config import Stage2Config
from .stage2_data_preprocessor import Stage2DataPreprocessor
from .deepinsight_converter import DeepInsightConverter
from .cnn_model import Stage2CNNTrainer
from .evaluator import Stage2Evaluator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TrainStage2")


def run_stage2_training(
    dataset_path: Optional[str] = None,
    stage1_filter_path: Optional[str] = None,
    output_dir: str = "stage2_output",
    benign_tn_keep_ratio: float = 0.15,
    epochs: int = 20,
    batch_size: int = 128,
    image_size: int = 32,
    feature_extractor: str = "tsne",
    discretization: str = "lsa",
    pretrained: bool = False,
):
    os.makedirs(output_dir, exist_ok=True)
    config = Stage2Config(
        IMAGE_SIZE=(image_size, image_size),
        FEATURE_EXTRACTOR=feature_extractor,
        DISCRETIZATION=discretization,
        BENIGN_TN_KEEP_RATIO=benign_tn_keep_ratio,
        PRETRAINED=pretrained,
        ADAPT_SMALL_INPUT_STRIDE=(image_size <= 64),
        EPOCHS=epochs,
        BATCH_SIZE=batch_size,
    )

    # 1. Preparazione dati senza leakage (ricostruisce split Fase 1 + riduce benigni in Train)
    data_prep = Stage2DataPreprocessor(
        config=config,
        benign_tn_keep_ratio=benign_tn_keep_ratio,
    )
    splits = data_prep.prepare_stage2_splits(
        dataset_path=dataset_path,
        stage1_filter_path=stage1_filter_path,
    )

    X_train = splits["X_train"]
    y_train = splits["y_train"]
    X_val = splits["X_val"]
    y_val = splits["y_val"]
    X_test = splits["X_test"]
    y_test = splits["y_test"]
    class_names = splits["class_names"]

    # 2. Fitting puro di DeepInsightConverter sulle 70 feature pulite di Train
    converter = DeepInsightConverter(config=config)
    converter.fit(X_train)
    converter.save_feature_density_plot(
        os.path.join(output_dir, "deepinsight_feature_density.png")
    )

    # 3. Addestramento MobileNetV3-Small sulle immagini DeepInsight
    trainer = Stage2CNNTrainer(
        converter=converter,
        num_classes=len(class_names),
        config=config,
    )
    trainer.fit(X_train, y_train, X_val, y_val)

    # 4. Salvataggio Modello, Converter e DataPreprocessor
    model_dir = os.path.join(output_dir, "stage2_model")
    trainer.save(model_dir)
    data_prep.save(os.path.join(model_dir, "stage2_data_preprocessor.joblib"))

    # 5. Valutazione Finale sul Test Set (flussi inoltrati dallo Stadio 1)
    evaluator = Stage2Evaluator()
    eval_results = evaluator.evaluate(
        trainer=trainer,
        X_test_scaled=X_test,
        y_test=y_test,
        class_names=class_names,
        output_dir=output_dir,
    )

    return {
        "trainer": trainer,
        "data_preprocessor": data_prep,
        "converter": converter,
        "eval_results": eval_results,
        "model_dir": model_dir,
        "output_dir": output_dir,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Stadio 2 NIDS: Trasformazione DeepInsight + Addestramento MobileNetV3"
    )
    parser.add_argument("--dataset-path", "-d", type=str, default=None,
                        help="Percorso al dataset CSV (default: dataset/cicids2018_compact_sort.csv)")
    parser.add_argument("--stage1-filter", "-f", type=str, default=None,
                        help="Percorso al file stage1_best_filter.joblib")
    parser.add_argument("--output-dir", "-o", type=str, default="stage2_output",
                        help="Directory di destinazione per modello CNN, report e grafici")
    parser.add_argument("--benign-ratio", type=float, default=0.15,
                        help="Quota di Benign TN mantenuti nel Training Set della CNN (default: 0.15)")
    parser.add_argument("--epochs", "-e", type=int, default=20, help="Numero di epoche CNN")
    parser.add_argument("--batch-size", "-b", type=int, default=128, help="Dimensione batch")
    parser.add_argument("--image-size", type=int, default=32, help="Lato immagine quadrata DeepInsight (es. 32 o 64)")
    parser.add_argument("--extractor", type=str, default="tsne", choices=["tsne", "pca", "kpca"],
                        help="Algoritmo di riduzione 2D per DeepInsight")
    parser.add_argument("--discretization", type=str, default="lsa", choices=["bin", "lsa"],
                        help="Metodo di discretizzazione pixel di DeepInsight")
    parser.add_argument("--pretrained", action="store_true",
                        help="Usa pesi pre-addestrati ImageNet per resnet18")

    args = parser.parse_args()
    run_stage2_training(
        dataset_path=args.dataset_path,
        stage1_filter_path=args.stage1_filter,
        output_dir=args.output_dir,
        benign_tn_keep_ratio=args.benign_ratio,
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        feature_extractor=args.extractor,
        discretization=args.discretization,
        pretrained=args.pretrained,
    )


if __name__ == "__main__":
    main()