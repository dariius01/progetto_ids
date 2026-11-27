# Report Comparativo - Stadio 1: Filtraggio Binario NIDS

## 1. Obiettivo Operativo
Il Primo Stadio deve analizzare ad alta velocità i flussi di rete e filtrare il traffico **benigno**, garantendo un **bassissimo tasso di falsi negativi (FNR)** in modo che gli attacchi non sfuggano e vengano passati al Secondo Stadio (CNN per classificazione specifica dell'attacco).

## 2. Metriche dei Modelli Valutati
| Modello | Accuracy | Recall Malevolo | Precision | F1-Score | MCC | FNR (% sfuggiti) | FAR / FPR (% a CNN) | ROC-AUC | Train Time (s) | Test Time (s) | Throughput (flussi/s) | Latenza (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DecisionTree** | 82.84% | 98.37% | 76.68% | 0.8619 | 0.6800 | 1.63% | 35.69% | 0.9818 | 9.54 | 0.0155 | 2,838,663 | 0.35 |
| **RandomForest** | 83.72% | 98.46% | 77.62% | 0.8681 | 0.6957 | 1.54% | 33.87% | 0.9840 | 20.77 | 0.1282 | 342,291 | 2.92 |
| **ExtraTrees** | 77.86% | 99.20% | 71.32% | 0.8298 | 0.5990 | 0.80% | 47.61% | 0.9801 | 14.06 | 0.1125 | 389,977 | 2.56 |
| **XGBoost** | 81.20% | 99.24% | 74.60% | 0.8517 | 0.6563 | 0.76% | 40.32% | 0.9848 | 3.90 | 0.0315 | 1,392,610 | 0.72 |
| **LightGBM** | 88.92% | 98.96% | 83.66% | 0.9067 | 0.7892 | 1.04% | 23.06% | 0.9903 | 11.65 | 0.3276 | 133,892 | 7.47 |

## 3. Matrici di Confusione

### Modello: DecisionTree
- **True Negatives (Benigni filtrati correttamente)**: 12,862
- **False Positives (Benigni inviati a CNN)**: 7,138
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 388
- **True Positives (Attacchi intercettati e passati a CNN)**: 23,477

### Modello: RandomForest
- **True Negatives (Benigni filtrati correttamente)**: 13,226
- **False Positives (Benigni inviati a CNN)**: 6,774
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 367
- **True Positives (Attacchi intercettati e passati a CNN)**: 23,498

### Modello: ExtraTrees
- **True Negatives (Benigni filtrati correttamente)**: 10,478
- **False Positives (Benigni inviati a CNN)**: 9,522
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 190
- **True Positives (Attacchi intercettati e passati a CNN)**: 23,675

### Modello: XGBoost
- **True Negatives (Benigni filtrati correttamente)**: 11,936
- **False Positives (Benigni inviati a CNN)**: 8,064
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 181
- **True Positives (Attacchi intercettati e passati a CNN)**: 23,684

### Modello: LightGBM
- **True Negatives (Benigni filtrati correttamente)**: 15,387
- **False Positives (Benigni inviati a CNN)**: 4,613
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 248
- **True Positives (Attacchi intercettati e passati a CNN)**: 23,617
