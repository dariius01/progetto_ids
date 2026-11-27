# Report Valutazione - Stadio 2: DeepInsight + CNN

## 1. Metriche Globali
- **Accuracy**: 84.76%
- **Macro-F1**: 0.8084
- **Weighted-F1**: 0.8516
- **Macro-Precision**: 78.80%
- **Macro-Recall**: 84.12%
- **Throughput (DeepInsight + CNN)**: 1,583 flussi/s
- **Latenza media**: 631.86 µs/flusso

## 2. Prestazioni per Macro-Categoria
| Macro-Categoria | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Benign** | 75.43% | 63.83% | 0.6915 | 9,052 |
| **Botnet** | 99.94% | 100.00% | 0.9997 | 5,000 |
| **Brute_Force** | 76.54% | 95.10% | 0.8482 | 10,000 |
| **DoS_DDoS** | 98.02% | 89.39% | 0.9351 | 27,544 |
| **Infiltration** | 44.68% | 58.03% | 0.5049 | 4,498 |
| **Web_Attacks** | 78.17% | 98.35% | 0.8710 | 182 |