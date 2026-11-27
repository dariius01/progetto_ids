# Report Comparativo - Stadio 1: Filtraggio Binario NIDS

## 1. Obiettivo Operativo
Il Primo Stadio deve analizzare ad alta velocità i flussi di rete e filtrare il traffico **benigno**, garantendo un **bassissimo tasso di falsi negativi (FNR)** in modo che gli attacchi non sfuggano e vengano passati al Secondo Stadio (CNN per classificazione specifica dell'attacco).

## 2. Metriche dei Modelli Valutati
| Modello | Accuracy | Recall Malevolo | Precision | F1-Score | MCC | FNR (% sfuggiti) | FAR / FPR (% a CNN) | ROC-AUC | Train Time (s) | Test Time (s) | Throughput (flussi/s) | Latenza (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DecisionTree** | 92.30% | 94.73% | 91.42% | 0.9305 | 0.8449 | 5.27% | 10.61% | 0.9818 | 9.56 | 0.0148 | 2,957,756 | 0.34 |
| **RandomForest** | 90.78% | 95.74% | 88.30% | 0.9187 | 0.8162 | 4.26% | 15.14% | 0.9840 | 20.61 | 0.1335 | 328,518 | 3.04 |
| **ExtraTrees** | 89.02% | 95.28% | 86.04% | 0.9042 | 0.7819 | 4.72% | 18.45% | 0.9801 | 14.47 | 0.1172 | 374,162 | 2.67 |
| **XGBoost** | 89.37% | 96.66% | 85.65% | 0.9082 | 0.7911 | 3.34% | 19.33% | 0.9848 | 4.02 | 0.0348 | 1,261,543 | 0.79 |
| **LightGBM** | 91.44% | 97.83% | 87.82% | 0.9256 | 0.8322 | 2.17% | 16.18% | 0.9903 | 11.72 | 0.3278 | 133,826 | 7.47 |

## 3. Matrici di Confusione

### Modello: DecisionTree
- **True Negatives (Benigni filtrati correttamente)**: 17,879
- **False Positives (Benigni inviati a CNN)**: 2,121
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 1,257
- **True Positives (Attacchi intercettati e passati a CNN)**: 22,608

### Modello: RandomForest
- **True Negatives (Benigni filtrati correttamente)**: 16,973
- **False Positives (Benigni inviati a CNN)**: 3,027
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 1,017
- **True Positives (Attacchi intercettati e passati a CNN)**: 22,848

### Modello: ExtraTrees
- **True Negatives (Benigni filtrati correttamente)**: 16,310
- **False Positives (Benigni inviati a CNN)**: 3,690
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 1,127
- **True Positives (Attacchi intercettati e passati a CNN)**: 22,738

### Modello: XGBoost
- **True Negatives (Benigni filtrati correttamente)**: 16,134
- **False Positives (Benigni inviati a CNN)**: 3,866
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 797
- **True Positives (Attacchi intercettati e passati a CNN)**: 23,068

### Modello: LightGBM
- **True Negatives (Benigni filtrati correttamente)**: 16,763
- **False Positives (Benigni inviati a CNN)**: 3,237
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 518
- **True Positives (Attacchi intercettati e passati a CNN)**: 23,347
