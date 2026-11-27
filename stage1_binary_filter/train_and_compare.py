"""
Script Principale di Addestramento, Confronto e Selezione del Modello per lo Stadio 1.
Esegue:
1. Caricamento e pulizia dei flussi di rete (CIC-IDS2018).
2. Preprocessing e split stratificato (Train / Validation / Test).
3. Addestramento dei 5 algoritmi (Decision Tree, Random Forest, Extra Trees, XGBoost, LightGBM).
4. Valutazione comparativa su Validation Set e selezione del modello vincente.
5. Salvataggio del filtro a cascata per il 2° stadio (CNN).
"""

import os
import argparse
import logging
from typing import Dict, Any, Optional

from .config import Stage1Config
from .data_preprocessor import FlowDataPreprocessor
from .model_factory import Stage1ModelFactory
from .evaluator import Stage1Evaluator
from .cascade_filter import CascadeFilter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TrainAndCompare")


def run_pipeline(
    data_path: str,
    output_dir: str = "stage1_output",
    sample_frac: Optional[float] = None,
    threshold: float = 0.40,
    selected_models: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Esegue il workflow completo di benchmark, comparazione e salvataggio dello Stadio 1.
    """
    os.makedirs(output_dir, exist_ok=True)
    config = Stage1Config(DEFAULT_DECISION_THRESHOLD=threshold)
    preprocessor = FlowDataPreprocessor(config=config)

    # 1. Caricamento dati reali
    logger.info(f"Caricamento dataset da: {data_path}")
    raw_df = preprocessor.load_and_merge_csv(data_path, sample_frac=sample_frac)

    # 2. Preprocessing e split stratificato
    splits = preprocessor.prepare_dataset_splits(raw_df)
    X_train = splits["X_train"]
    y_train = splits["y_train"]

    # Usa il Validation Set per confrontare i modelli senza contaminare il Test Set
    X_eval = splits.get("X_val", splits["X_test"])
    y_eval = splits.get("y_val", splits["y_test"])

    # 3. Istanziazione dei 5 modelli
    factory = Stage1ModelFactory(config=config)
    all_models = factory.get_all_models()

    if selected_models and selected_models.lower() != "all":
        wanted = [m.strip().lower() for m in selected_models.split(",")]
        filtered_models = {
            k: v for k, v in all_models.items()
            if k.lower() in wanted or any(w in k.lower() for w in wanted)
        }
        all_models = filtered_models

    if not all_models:
        raise ValueError("Nessun modello valido selezionato per l'addestramento.")

    logger.info(f"Modelli in gara: {list(all_models.keys())}")

    # 4. Benchmarking ed Evaluator (su Validation Set)
    evaluator = Stage1Evaluator(config=config)
    df_comparison, best_model_name, best_model_instance = evaluator.compare_all(
        models_dict=all_models,
        X_train=X_train,
        y_train=y_train,
        X_test=X_eval,
        y_test=y_eval,
        threshold=threshold
    )

    # 5. Salvataggio Report Comparativo
    csv_report_path = os.path.join(output_dir, "stage1_comparison_results.csv")
    df_comparison.to_csv(csv_report_path, index=False)

    md_report = evaluator.generate_detailed_markdown_report()
    md_report_path = os.path.join(output_dir, "stage1_report.md")
    with open(md_report_path, "w", encoding="utf-8") as f:
        f.write(md_report)
    logger.info(f"Report comparativo salvato in: {md_report_path}")

    # 6. Creazione e Salvataggio del Filtro a Cascata con il Modello Vincitore
    cascade_filter = CascadeFilter(
        model=best_model_instance,
        preprocessor=preprocessor,
        model_name=best_model_name,
        threshold=threshold,
        config=config
    )

    best_filter_path = os.path.join(output_dir, "stage1_best_filter.joblib")
    cascade_filter.save(best_filter_path)

    # 7. Simulazione rapida di inoltro su X_test (dati mai visti in training/selezione)
    logger.info("\n--- SIMULAZIONE INOLTRO SU X_TEST VERSO IL 2° STADIO (CNN) ---")
    filter_result = cascade_filter.filter_preprocessed(
        X_processed=splits["X_test"],
        y_multiclass=splits["y_test_multiclass"],
        y_binary=splits["y_test"]
    )

    return {
        "comparison_table": df_comparison,
        "best_model_name": best_model_name,
        "filter_path": best_filter_path,
        "summary_stats": filter_result["summary_stats"]
    }


def main():
    parser = argparse.ArgumentParser(
        description="Stadio 1 NIDS: Addestramento e Comparazione Algoritmi di Filtraggio Binario"
    )
    parser.add_argument(
        "--data-path", "-d", type=str, required=True,
        help="Percorso al file CSV o pattern glob (es. 'data/*.csv') di CIC-IDS2018"
    )
    parser.add_argument(
        "--output-dir", "-o", type=str, default="stage1_output",
        help="Directory di destinazione per salvare modello vincitore e report"
    )
    parser.add_argument(
        "--sample-frac", "-s", type=float, default=None,
        help="Frazione di campionamento (es. 0.1 per il 10%%) per prove rapide"
    )
    parser.add_argument(
        "--threshold", "-t", type=float, default=0.40,
        help="Soglia decisionale (default: 0.40 per massimizzare il Recall malevolo)"
    )
    parser.add_argument(
        "--models", "-m", type=str, default="all",
        help="Lista separata da virgole di modelli da confrontare o 'all'"
    )

    args = parser.parse_args()

    run_pipeline(
        data_path=args.data_path,
        output_dir=args.output_dir,
        sample_frac=args.sample_frac,
        threshold=args.threshold,
        selected_models=args.models
    )


if __name__ == "__main__":
    main()