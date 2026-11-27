# Report Comparativo - Stadio 1: Filtraggio Binario NIDS

## 1. Obiettivo Operativo
Il Primo Stadio deve analizzare ad alta velocità i flussi di rete e filtrare il traffico **benigno**, garantendo un **bassissimo tasso di falsi negativi (FNR)** in modo che gli attacchi non sfuggano e vengano passati al Secondo Stadio (CNN per classificazione specifica dell'attacco).

## 2. Metriche dei Modelli Valutati
| Modello | Accuracy | Recall Malevolo | Precision | F1-Score | MCC | FNR (% sfuggiti) | FAR / FPR (% a CNN) | ROC-AUC | Train Time (s) | Test Time (s) | Throughput (flussi/s) | Latenza (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DecisionTree** | 94.58% | 92.63% | 97.28% | 0.9490 | 0.8925 | 7.37% | 3.09% | 0.9818 | 9.27 | 0.0173 | 2,535,212 | 0.39 |
| **RandomForest** | 94.67% | 92.45% | 97.62% | 0.9497 | 0.8946 | 7.55% | 2.69% | 0.9843 | 115.35 | 0.2425 | 180,916 | 5.53 |
| **ExtraTrees** | 94.80% | 92.32% | 98.01% | 0.9508 | 0.8976 | 7.68% | 2.24% | 0.9837 | 90.35 | 0.2617 | 167,593 | 5.97 |
| **XGBoost** | 94.68% | 92.75% | 97.34% | 0.9499 | 0.8944 | 7.25% | 3.02% | 0.9853 | 22.37 | 0.1720 | 255,094 | 3.92 |
| **LightGBM** | 94.98% | 93.24% | 97.41% | 0.9528 | 0.9001 | 6.76% | 2.96% | 0.9903 | 11.80 | 0.3752 | 116,925 | 8.55 |

## 3. Matrici di Confusione

### Modello: DecisionTree
- **True Negatives (Benigni filtrati correttamente)**: 19,382
- **False Positives (Benigni inviati a CNN)**: 618
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 1,759
- **True Positives (Attacchi intercettati e passati a CNN)**: 22,106

### Modello: RandomForest
- **True Negatives (Benigni filtrati correttamente)**: 19,463
- **False Positives (Benigni inviati a CNN)**: 537
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 1,802
- **True Positives (Attacchi intercettati e passati a CNN)**: 22,063

### Modello: ExtraTrees
- **True Negatives (Benigni filtrati correttamente)**: 19,552
- **False Positives (Benigni inviati a CNN)**: 448
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 1,833
- **True Positives (Attacchi intercettati e passati a CNN)**: 22,032

### Modello: XGBoost
- **True Negatives (Benigni filtrati correttamente)**: 19,395
- **False Positives (Benigni inviati a CNN)**: 605
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 1,730
- **True Positives (Attacchi intercettati e passati a CNN)**: 22,135

### Modello: LightGBM
- **True Negatives (Benigni filtrati correttamente)**: 19,409
- **False Positives (Benigni inviati a CNN)**: 591
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 1,613
- **True Positives (Attacchi intercettati e passati a CNN)**: 22,252
