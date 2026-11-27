# Report Comparativo - Stadio 1: Filtraggio Binario NIDS

## 1. Obiettivo Operativo
Il Primo Stadio deve analizzare ad alta velocità i flussi di rete e filtrare il traffico **benigno**, garantendo un **bassissimo tasso di falsi negativi (FNR)** in modo che gli attacchi non sfuggano e vengano passati al Secondo Stadio (CNN per classificazione specifica dell'attacco).

## 2. Metriche dei Modelli Valutati
| Modello | Accuracy | Recall Malevolo | Precision | F1-Score | MCC | FNR (% sfuggiti) | FAR / FPR (% a CNN) | ROC-AUC | Train Time (s) | Test Time (s) | Throughput (flussi/s) | Latenza (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DecisionTree** | 92.70% | 94.16% | 92.55% | 0.9335 | 0.8527 | 5.84% | 9.04% | 0.9767 | 8.30 | 0.0122 | 3,603,348 | 0.28 |
| **RandomForest** | 92.76% | 94.57% | 92.31% | 0.9343 | 0.8541 | 5.43% | 9.40% | 0.9840 | 19.62 | 0.1059 | 414,231 | 2.41 |
| **ExtraTrees** | 91.44% | 94.10% | 90.55% | 0.9229 | 0.8277 | 5.90% | 11.72% | 0.9801 | 13.91 | 0.1008 | 435,248 | 2.30 |
| **XGBoost** | 92.52% | 94.99% | 91.57% | 0.9325 | 0.8494 | 5.01% | 10.44% | 0.9848 | 3.25 | 0.0253 | 1,736,588 | 0.58 |
| **LightGBM** | 92.94% | 96.28% | 91.23% | 0.9369 | 0.8586 | 3.72% | 11.04% | 0.9893 | 2.49 | 0.0728 | 602,548 | 1.66 |

## 3. Matrici di Confusione

### Modello: DecisionTree
- **True Negatives (Benigni filtrati correttamente)**: 18,191
- **False Positives (Benigni inviati a CNN)**: 1,809
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 1,394
- **True Positives (Attacchi intercettati e passati a CNN)**: 22,471

### Modello: RandomForest
- **True Negatives (Benigni filtrati correttamente)**: 18,121
- **False Positives (Benigni inviati a CNN)**: 1,879
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 1,296
- **True Positives (Attacchi intercettati e passati a CNN)**: 22,569

### Modello: ExtraTrees
- **True Negatives (Benigni filtrati correttamente)**: 17,655
- **False Positives (Benigni inviati a CNN)**: 2,345
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 1,408
- **True Positives (Attacchi intercettati e passati a CNN)**: 22,457

### Modello: XGBoost
- **True Negatives (Benigni filtrati correttamente)**: 17,913
- **False Positives (Benigni inviati a CNN)**: 2,087
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 1,195
- **True Positives (Attacchi intercettati e passati a CNN)**: 22,670

### Modello: LightGBM
- **True Negatives (Benigni filtrati correttamente)**: 17,792
- **False Positives (Benigni inviati a CNN)**: 2,208
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 887
- **True Positives (Attacchi intercettati e passati a CNN)**: 22,978
