import os
import json
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix

from stage2_deepinsight_cnn.config import Stage2Config
from stage2_deepinsight_cnn.stage2_data_preprocessor import Stage2DataPreprocessor
from stage2_deepinsight_cnn.cascade_pipeline import FullCascadeNIDS


def main():
    config = Stage2Config()
    # Usiamo esplicitamente il filtro che contiene LightGBM
    lgbm_filter_path = os.path.join("stage1_test", "new_stage1_test_t01", "stage1_best_filter.joblib")
    stage2_model_dir = os.path.join("stage2_final_resnet", "stage2_model")
    out_json = os.path.join("stage2_final_resnet", "exp1b_lgbm_thresholds.json")

    s2_prep = Stage2DataPreprocessor.load(
        os.path.join(stage2_model_dir, "stage2_data_preprocessor.joblib")
    )

    splits = s2_prep.prepare_stage2_splits(
        dataset_path=config.DEFAULT_DATASET_PATH,
        stage1_filter_path=lgbm_filter_path,
    )
    raw_df = s2_prep.stage1_preprocessor.load_and_merge_csv(config.DEFAULT_DATASET_PATH)
    raw_test_df = raw_df.loc[splits["X_test_full_df"].index]
    y_true = s2_prep.decode_labels(splits["y_test_full_multi"])
    class_names = splits["class_names"]

    cascade = FullCascadeNIDS.load(
        stage1_filter_path=lgbm_filter_path,
        stage2_model_dir=stage2_model_dir,
        device="cpu",
    )
    print(f"Modello Stadio 1 attivo: {cascade.stage1.model_name}")

    thresholds = [0.10, 0.12, 0.15, 0.18, 0.20]
    results = []

    print("\n" + "=" * 102)
    print("ESPERIMENTO 1B - LIGHTGBM CON SOGLIE DIVERSE + STADIO 2 RESNET-18")
    print("=" * 102)
    print(
        f"{'Soglia':<10} | {'Filtrati S1':<12} | {'Flussi/s':<9} | {'Acc %':<8} | "
        f"{'Macro-F1':<9} | {'W-F1':<8} | {'Benign Rec':<10} | {'Inf Rec':<8} | {'Web Rec':<8}"
    )
    print("-" * 102)

    for th in thresholds:
        cascade.stage1.threshold = th
        res = cascade.predict(raw_test_df)
        summary = res["summary"]
        y_pred = res["predictions_df"].loc[raw_test_df.index, "final_prediction"].values

        acc = accuracy_score(y_true, y_pred)
        mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        wf1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        b_rec = recall_score(y_true, y_pred, labels=["Benign"], average=None, zero_division=0)[0]
        i_rec = recall_score(y_true, y_pred, labels=["Infiltration"], average=None, zero_division=0)[0]
        w_rec = recall_score(y_true, y_pred, labels=["Web_Attacks"], average=None, zero_division=0)[0]

        tag = " (Base)" if th == 0.10 else ""
        print(
            f"{str(th) + tag:<10} | {summary['stage1_reduction_pct']:>10.2f}% | "
            f"{summary['cascade_throughput_flows_sec']:>8,.0f} | {acc*100:>6.2f}% | "
            f"{mf1:>8.4f} | {wf1:>7.4f} | {b_rec*100:>8.2f}% | {i_rec*100:>6.2f}% | {w_rec*100:>6.2f}%"
        )

        results.append({
            "stage1_model": cascade.stage1.model_name,
            "stage1_threshold": th,
            "stage1_reduction_pct": float(summary["stage1_reduction_pct"]),
            "throughput_flows_sec": float(summary["cascade_throughput_flows_sec"]),
            "overall_accuracy": float(acc),
            "overall_macro_f1": float(mf1),
            "overall_weighted_f1": float(wf1),
            "benign_recall": float(b_rec),
            "infiltration_recall": float(i_rec),
            "web_attacks_recall": float(w_rec),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=class_names).tolist(),
        })

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "experiment": "1B_lightgbm_thresholds",
                "class_names": class_names,
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\nNuovo output salvato in: {out_json} (baseline originale intatta)")


if __name__ == "__main__":
    main()