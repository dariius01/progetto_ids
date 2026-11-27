# Report Comparativo - Stadio 1: Filtraggio Binario NIDS

## 1. Obiettivo Operativo
Il Primo Stadio deve analizzare ad alta velocità i flussi di rete e filtrare il traffico **benigno**, garantendo un **bassissimo tasso di falsi negativi (FNR)** in modo che gli attacchi non sfuggano e vengano passati al Secondo Stadio (CNN per classificazione specifica dell'attacco).

## 2. Metriche dei Modelli Valutati
| Modello | Accuracy | Recall Malevolo | Precision | F1-Score | MCC | FNR (% sfuggiti) | FAR / FPR (% a CNN) | ROC-AUC | Train Time (s) | Test Time (s) | Throughput (flussi/s) | Latenza (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** | 88.39% | 99.09% | 82.91% | 0.9028 | 0.7803 | 0.91% | 24.38% | 0.9902 | 5.77 | 0.1696 | 258,677 | 3.87 |

## 3. Matrici di Confusione

### Modello: LightGBM
- **True Negatives (Benigni filtrati correttamente)**: 15,124
- **False Positives (Benigni inviati a CNN)**: 4,876
- **False Negatives (Attacchi sfuggiti al filtro - CRITICO)**: 217
- **True Positives (Attacchi intercettati e passati a CNN)**: 23,648
