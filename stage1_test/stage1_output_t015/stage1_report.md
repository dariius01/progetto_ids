# Report Comparativo - Stadio 1: Filtraggio Binario NIDS

## 1. Obiettivo Operativo
Il Primo Stadio deve analizzare ad alta velocità i flussi di rete e filtrare il traffico **benigno**, garantendo un **bassissimo tasso di falsi negativi (FNR)** in modo che gli attacchi non sfuggano e vengano passati al Secondo Stadio (CNN per classificazione specifica dell'attacco).

## 2. Metriche dei Modelli Valutati
| Modello | Accuracy | Recall Malevolo | Precision | F1-Score | MCC | FNR (% sfuggiti) | FAR / FPR (% a CNN) | ROC-AUC | Train Time (s) | Test Time (s) | Throughput (flussi/s) | Latenza (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DecisionTree** | 91.71% | 94.80% | 90.43% | 0.9256 | 0.8334 | 5.20% | 11.96% | 0.9767 | 8.21 | 0.0109 | 4,012,826 | 0.25 |
| **RandomForest** | 90.78% | 95.74% | 88.30% | 0.9187 | 0.8162 | 4.26% | 15.14% | 0.9840 | 19.64 | 0.0972 | 451,273 | 2.22 |
| **ExtraTrees** | 89.02% | 95.28% | 86.04% | 0.9042 | 0.7819 | 4.72% | 18.45% | 0.9801 | 14.22 | 0.1086 | 403,847 | 2.48 |
| **XGBoost** | 89.37% | 96.66% | 85.65% | 0.9082 | 0.7911 | 3.34% | 19.33% | 0.9848 | 3.21 | 0.0280 | 1,569,011 | 0.64 |
| **LightGBM** | 91.60% | 97.27% | 88.45% | 0.9265 | 0.8342 | 2.73% | 15.16% | 0.9893 | 2.57 | 0.0759 | 577,747 | 1.73 |

## 3. Matrici di Confusione

### Modello: DecisionTree
- **True Negatives (Benigni filtrati correttamente)**: 17,607
- **False Positives (Benigni inviati a CNN)**: 2,393
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 1,242
- **True Positives (Attacchi intercettati e passati a CNN)**: 22,623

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
- **True Negatives (Benigni filtrati correttamente)**: 16,968
- **False Positives (Benigni inviati a CNN)**: 3,032
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 651
- **True Positives (Attacchi intercettati e passati a CNN)**: 23,214
