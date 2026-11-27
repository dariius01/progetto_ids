import os
import json
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)

from stage2_deepinsight_cnn.config import Stage2Config
from stage2_deepinsight_cnn.stage2_data_preprocessor import Stage2DataPreprocessor
from stage2_deepinsight_cnn.cascade_pipeline import FullCascadeNIDS


def main():
    config = Stage2Config()
    stage2_model_dir = os.path.join("stage2_final_resnet", "stage2_model")
    output_dir = "stage2_final_resnet"
    out_json = os.path.join(output_dir, "exp1a_infiltration_threshold.json")

    # 1. Caricamento modelli e ricostruzione Test Set vergine (87.730 flussi)
    s2_prep = Stage2DataPreprocessor.load(
        os.path.join(stage2_model_dir, "stage2_data_preprocessor.joblib")
    )
    stage1_path = s2_prep._resolve_filter_path(None)

    splits = s2_prep.prepare_stage2_splits(
        dataset_path=config.DEFAULT_DATASET_PATH,
        stage1_filter_path=stage1_path,
    )
    raw_df = s2_prep.stage1_preprocessor.load_and_merge_csv(config.DEFAULT_DATASET_PATH)
    raw_test_df = raw_df.loc[splits["X_test_full_df"].index]

    cascade = FullCascadeNIDS.load(
        stage1_filter_path=stage1_path,
        stage2_model_dir=stage2_model_dir,
        device="cpu",
    )

    # 2. Inferenza singola (preserva allineamento esatto degli indici)
    res = cascade.predict(raw_test_df)
    preds_df = res["predictions_df"].loc[raw_test_df.index]

    y_true = s2_prep.decode_labels(splits["y_test_full_multi"])
    base_preds = preds_df["final_prediction"].values
    confidences = preds_df["stage2_confidence"].values
    class_names = splits["class_names"]

    # 3. Test di diverse soglie di confidenza per Infiltration
    thresholds = [0.0, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    experiments = []

    print("\n" + "=" * 96)
    print("ESPERIMENTO 1A - OTTIMIZZAZIONE SOGLIA DI CONFIDENZA SU 'Infiltration'")
    print("=" * 96)
    print(
        f"{'Soglia T':<10} | {'Acc %':<8} | {'Macro-F1':<9} | {'W-F1':<8} | "
        f"{'Benign Rec':<10} | {'Inf Prec':<9} | {'Inf Rec':<9} | {'Inf F1':<8} | {'FP Benign->Inf':<14}"
    )
    print("-" * 96)

    best_exp = None
    best_macro_f1 = -1.0

    for t in thresholds:
        y_pred_t = base_preds.copy()
        if t > 0.0:
            mask_low_conf = (y_pred_t == "Infiltration") & (confidences < t)
            y_pred_t[mask_low_conf] = "Benign"

        acc = accuracy_score(y_true, y_pred_t)
        macro_f1 = f1_score(y_true, y_pred_t, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_true, y_pred_t, average="weighted", zero_division=0)

        benign_rec = recall_score(y_true, y_pred_t, labels=["Benign"], average=None, zero_division=0)[0]
        inf_prec = precision_score(y_true, y_pred_t, labels=["Infiltration"], average=None, zero_division=0)[0]
        inf_rec = recall_score(y_true, y_pred_t, labels=["Infiltration"], average=None, zero_division=0)[0]
        inf_f1 = f1_score(y_true, y_pred_t, labels=["Infiltration"], average=None, zero_division=0)[0]

        cm = confusion_matrix(y_true, y_pred_t, labels=class_names)
        fp_benign_to_inf = int(cm[class_names.index("Benign"), class_names.index("Infiltration")])

        tag = " (Base)" if t == 0.0 else ""
        print(
            f"{str(t) + tag:<10} | {acc*100:>6.2f}% | {macro_f1:>8.4f} | {weighted_f1:>7.4f} | "
            f"{benign_rec*100:>8.2f}% | {inf_prec*100:>7.2f}% | {inf_rec*100:>7.2f}% | "
            f"{inf_f1:>7.4f} | {fp_benign_to_inf:>14,}"
        )

        record = {
            "infiltration_confidence_threshold": t,
            "overall_accuracy": float(acc),
            "overall_macro_f1": float(macro_f1),
            "overall_weighted_f1": float(weighted_f1),
            "benign_recall": float(benign_rec),
            "infiltration_precision": float(inf_prec),
            "infiltration_recall": float(inf_rec),
            "infiltration_f1": float(inf_f1),
            "fp_benign_to_infiltration": fp_benign_to_inf,
            "confusion_matrix": cm.tolist(),
        }
        experiments.append(record)

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_exp = (t, y_pred_t, record)

    # 4. Stampa report dettagliato della soglia migliore e salvataggio su nuovo file
    best_t, best_preds, best_rec = best_exp
    print("\n" + "=" * 96)
    print(f"MIGLIOR SOGLIA TROVATA: T = {best_t} (Macro-F1: {best_rec['overall_macro_f1']:.4f}, Accuracy: {best_rec['overall_accuracy']*100:.2f}%)")
    print("=" * 96)
    print(classification_report(y_true, best_preds, labels=class_names, digits=4, zero_division=0))

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "experiment": "1A_infiltration_confidence_threshold",
                "best_threshold": best_t,
                "best_metrics": best_rec,
                "all_thresholds": experiments,
                "class_names": class_names,
            },
            f,
            indent=2,
        )
    print(f"Nuovo output salvato in: {out_json} (file baseline originale intatto)")


if __name__ == "__main__":
    main()