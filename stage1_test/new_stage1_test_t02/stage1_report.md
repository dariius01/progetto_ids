# Report Comparativo - Stadio 1: Filtraggio Binario NIDS

## 1. Obiettivo Operativo
Il Primo Stadio deve analizzare ad alta velocità i flussi di rete e filtrare il traffico **benigno**, garantendo un **bassissimo tasso di falsi negativi (FNR)** in modo che gli attacchi non sfuggano e vengano passati al Secondo Stadio (CNN per classificazione specifica dell'attacco).

## 2. Metriche dei Modelli Valutati
| Modello | Accuracy | Recall Malevolo | Precision | F1-Score | MCC | FNR (% sfuggiti) | FAR / FPR (% a CNN) | ROC-AUC | Train Time (s) | Test Time (s) | Throughput (flussi/s) | Latenza (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DecisionTree** | 93.15% | 94.13% | 93.34% | 0.9373 | 0.8619 | 5.87% | 8.01% | 0.9818 | 9.29 | 0.0150 | 2,924,197 | 0.34 |
| **RandomForest** | 92.76% | 94.57% | 92.31% | 0.9343 | 0.8541 | 5.43% | 9.40% | 0.9840 | 20.30 | 0.1382 | 317,417 | 3.15 |
| **ExtraTrees** | 91.44% | 94.10% | 90.55% | 0.9229 | 0.8277 | 5.90% | 11.72% | 0.9801 | 14.09 | 0.1291 | 339,858 | 2.94 |
| **XGBoost** | 92.52% | 94.99% | 91.57% | 0.9325 | 0.8494 | 5.01% | 10.44% | 0.9848 | 9.01 | 0.0788 | 556,901 | 1.80 |
| **LightGBM** | 92.76% | 96.86% | 90.51% | 0.9357 | 0.8557 | 3.14% | 12.12% | 0.9903 | 22.30 | 0.9826 | 44,641 | 22.40 |

## 3. Matrici di Confusione

### Modello: DecisionTree
- **True Negatives (Benigni filtrati correttamente)**: 18,398
- **False Positives (Benigni inviati a CNN)**: 1,602
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 1,402
- **True Positives (Attacchi intercettati e passati a CNN)**: 22,463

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
- **True Negatives (Benigni filtrati correttamente)**: 17,575
- **False Positives (Benigni inviati a CNN)**: 2,425
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 750
- **True Positives (Attacchi intercettati e passati a CNN)**: 23,115
