import os
import json
import argparse
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from stage2_deepinsight_cnn.config import Stage2Config
from stage2_deepinsight_cnn.stage2_data_preprocessor import Stage2DataPreprocessor
from stage2_deepinsight_cnn.cascade_pipeline import FullCascadeNIDS


def main():
    parser = argparse.ArgumentParser(
        description="Esperimento 1B: Cascata con Stadio 1 Decision Tree (soglia 0.15) + Stadio 2 attuale."
    )
    parser.add_argument(
        "--stage1-filter", "-f", type=str,
        default=os.path.join("stage1_test", "new_stage1_test_t015", "stage1_best_filter.joblib"),
        help="Percorso al file stage1_best_filter.joblib addestrato con soglia 0.15"
    )
    parser.add_argument(
        "--stage2-model-dir", "-m", type=str,
        default=os.path.join("stage2_final_resnet", "stage2_model"),
        help="Cartella del modello Stadio 2 attuale"
    )
    parser.add_argument(
        "--output-json", "-o", type=str,
        default=os.path.join("stage2_final_resnet", "exp1b_dt_t015.json"),
        help="Percorso del nuovo file JSON di output"
    )
    args = parser.parse_args()

    if not os.path.exists(args.stage1_filter):
        raise FileNotFoundError(
            f"Filtro Stadio 1 non trovato in: {args.stage1_filter}\n"
            "Specifica il percorso corretto con --stage1-filter <percorso_joblib>"
        )

    config = Stage2Config()
    s2_prep = Stage2DataPreprocessor.load(
        os.path.join(args.stage2_model_dir, "stage2_data_preprocessor.joblib")
    )

    # Ricostruisce l'esatto Test Set vergine (87.730 flussi)
    splits = s2_prep.prepare_stage2_splits(
        dataset_path=config.DEFAULT_DATASET_PATH,
        stage1_filter_path=args.stage1_filter,
    )
    raw_df = s2_prep.stage1_preprocessor.load_and_merge_csv(config.DEFAULT_DATASET_PATH)
    raw_test_df = raw_df.loc[splits["X_test_full_df"].index]

    # Carica Stadio 1 (Decision Tree @ 0.15) + Stadio 2 (ResNet-18 attuale)
    cascade = FullCascadeNIDS.load(
        stage1_filter_path=args.stage1_filter,
        stage2_model_dir=args.stage2_model_dir,
        device="cpu",
    )

    res = cascade.predict(raw_test_df)
    summary = res["summary"]
    y_true = s2_prep.decode_labels(splits["y_test_full_multi"])
    y_pred = res["predictions_df"].loc[raw_test_df.index, "final_prediction"].values
    class_names = splits["class_names"]

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    report_txt = classification_report(y_true, y_pred, labels=class_names, digits=4, zero_division=0)

    print("\n" + "=" * 76)
    print("ESPERIMENTO 1B - CASCATA CON DECISION TREE (SOGLIA 0.15) + RESNET-18")
    print("=" * 76)
    print(f"Filtro Stadio 1        : {args.stage1_filter}")
    print(f"Flussi totali valutati : {summary['total_flows']:,}")
    print(f"Bloccati da Stadio 1   : {summary['filtered_by_stage1']:,} ({summary['stage1_reduction_pct']:.2f}%)")
    print(f"Analizzati da Stadio 2 : {summary['analyzed_by_stage2_cnn']:,}")
    print(f"Throughput complessivo : {summary['cascade_throughput_flows_sec']:,.0f} flussi/s")
    print(f"Accuracy Globale       : {acc * 100:.2f}%  (Baseline: 89.65%)")
    print(f"Macro-F1 Globale       : {macro_f1:.4f}  (Baseline: 0.8426)")
    print(f"Weighted-F1 Globale    : {weighted_f1:.4f}  (Baseline: 0.8998)")
    print("-" * 76)
    print(report_txt)

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "experiment": "1B_decision_tree_threshold_0.15",
                "stage1_filter_path": args.stage1_filter,
                **summary,
                "overall_accuracy": float(acc),
                "overall_macro_f1": float(macro_f1),
                "overall_weighted_f1": float(weighted_f1),
                "confusion_matrix": cm.tolist(),
                "class_names": class_names,
            },
            f,
            indent=2,
        )
    print(f"Nuovo output salvato in: {args.output_json} (baseline originale intatta)")


if __name__ == "__main__":
    main()