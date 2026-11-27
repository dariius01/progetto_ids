# Report Comparativo - Stadio 1: Filtraggio Binario NIDS

## 1. Obiettivo Operativo
Il Primo Stadio deve analizzare ad alta velocità i flussi di rete e filtrare il traffico **benigno**, garantendo un **bassissimo tasso di falsi negativi (FNR)** in modo che gli attacchi non sfuggano e vengano passati al Secondo Stadio (CNN per classificazione specifica dell'attacco).

## 2. Metriche dei Modelli Valutati
| Modello | Accuracy | Recall Malevolo | Precision | F1-Score | MCC | FNR (% sfuggiti) | FAR / FPR (% a CNN) | ROC-AUC | Train Time (s) | Test Time (s) | Throughput (flussi/s) | Latenza (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DecisionTree** | 85.99% | 97.19% | 80.90% | 0.8830 | 0.7307 | 2.81% | 27.38% | 0.9767 | 8.29 | 0.0111 | 3,937,754 | 0.25 |
| **RandomForest** | 83.72% | 98.46% | 77.62% | 0.8681 | 0.6957 | 1.54% | 33.87% | 0.9840 | 19.49 | 0.1015 | 432,188 | 2.31 |
| **ExtraTrees** | 77.86% | 99.20% | 71.32% | 0.8298 | 0.5990 | 0.80% | 47.61% | 0.9801 | 13.81 | 0.1016 | 431,661 | 2.32 |
| **XGBoost** | 81.20% | 99.24% | 74.60% | 0.8517 | 0.6563 | 0.76% | 40.32% | 0.9848 | 3.23 | 0.0262 | 1,673,502 | 0.60 |
| **LightGBM** | 86.73% | 99.22% | 80.77% | 0.8905 | 0.7515 | 0.78% | 28.19% | 0.9893 | 2.76 | 0.1041 | 421,357 | 2.37 |

## 3. Matrici di Confusione

### Modello: DecisionTree
- **True Negatives (Benigni filtrati correttamente)**: 14,523
- **False Positives (Benigni inviati a CNN)**: 5,477
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 670
- **True Positives (Attacchi intercettati e passati a CNN)**: 23,195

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
- **True Negatives (Benigni filtrati correttamente)**: 14,362
- **False Positives (Benigni inviati a CNN)**: 5,638
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 185
- **True Positives (Attacchi intercettati e passati a CNN)**: 23,680
