# Report Comparativo - Stadio 1: Filtraggio Binario NIDS

## 1. Obiettivo Operativo
Il Primo Stadio deve analizzare ad alta velocità i flussi di rete e filtrare il traffico **benigno**, garantendo un **bassissimo tasso di falsi negativi (FNR)** in modo che gli attacchi non sfuggano e vengano passati al Secondo Stadio (CNN per classificazione specifica dell'attacco).

## 2. Metriche dei Modelli Valutati
| Modello | Accuracy | Recall Malevolo | Precision | F1-Score | MCC | FNR (% sfuggiti) | FAR / FPR (% a CNN) | ROC-AUC | Train Time (s) | Test Time (s) | Throughput (flussi/s) | Latenza (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DecisionTree** | 93.23% | 93.78% | 93.77% | 0.9378 | 0.8635 | 6.22% | 7.43% | 0.9767 | 8.35 | 0.0112 | 3,909,293 | 0.26 |
| **RandomForest** | 93.87% | 93.76% | 94.91% | 0.9433 | 0.8767 | 6.24% | 6.00% | 0.9840 | 19.51 | 0.0973 | 450,953 | 2.22 |
| **ExtraTrees** | 92.58% | 93.37% | 93.02% | 0.9319 | 0.8503 | 6.63% | 8.37% | 0.9801 | 14.00 | 0.1004 | 436,882 | 2.29 |
| **XGBoost** | 93.76% | 93.95% | 94.54% | 0.9425 | 0.8743 | 6.05% | 6.47% | 0.9848 | 3.70 | 0.0405 | 1,083,702 | 0.92 |
| **LightGBM** | 93.84% | 95.14% | 93.63% | 0.9438 | 0.8757 | 4.86% | 7.72% | 0.9893 | 2.59 | 0.0872 | 503,232 | 1.99 |

## 3. Matrici di Confusione

### Modello: DecisionTree
- **True Negatives (Benigni filtrati correttamente)**: 18,514
- **False Positives (Benigni inviati a CNN)**: 1,486
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 1,485
- **True Positives (Attacchi intercettati e passati a CNN)**: 22,380

### Modello: RandomForest
- **True Negatives (Benigni filtrati correttamente)**: 18,801
- **False Positives (Benigni inviati a CNN)**: 1,199
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 1,490
- **True Positives (Attacchi intercettati e passati a CNN)**: 22,375

### Modello: ExtraTrees
- **True Negatives (Benigni filtrati correttamente)**: 18,327
- **False Positives (Benigni inviati a CNN)**: 1,673
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 1,583
- **True Positives (Attacchi intercettati e passati a CNN)**: 22,282

### Modello: XGBoost
- **True Negatives (Benigni filtrati correttamente)**: 18,706
- **False Positives (Benigni inviati a CNN)**: 1,294
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 1,443
- **True Positives (Attacchi intercettati e passati a CNN)**: 22,422

### Modello: LightGBM
- **True Negatives (Benigni filtrati correttamente)**: 18,456
- **False Positives (Benigni inviati a CNN)**: 1,544
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 1,159
- **True Positives (Attacchi intercettati e passati a CNN)**: 22,706
