# Report Valutazione - Stadio 2: DeepInsight + CNN

## 1. Metriche Globali
- **Accuracy**: 83.53%
- **Macro-F1**: 0.7778
- **Weighted-F1**: 0.8407
- **Macro-Precision**: 74.53%
- **Macro-Recall**: 84.50%
- **Throughput (DeepInsight + CNN)**: 2,635 flussi/s
- **Latenza media**: 379.45 µs/flusso

## 2. Prestazioni per Macro-Categoria
| Macro-Categoria | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Benign** | 80.91% | 72.29% | 0.7635 | 1,530 |
| **Botnet** | 99.34% | 99.87% | 0.9960 | 750 |
| **Brute_Force** | 68.70% | 97.47% | 0.8060 | 1,500 |
| **DoS_DDoS** | 98.52% | 83.71% | 0.9051 | 4,132 |
| **Infiltration** | 47.81% | 57.23% | 0.5210 | 650 |
| **Web_Attacks** | 51.92% | 96.43% | 0.6750 | 28 |