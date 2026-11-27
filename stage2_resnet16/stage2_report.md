# Report Valutazione - Stadio 2: DeepInsight + CNN

## 1. Metriche Globali
- **Accuracy**: 86.08%
- **Macro-F1**: 0.8020
- **Weighted-F1**: 0.8623
- **Macro-Precision**: 77.84%
- **Macro-Recall**: 83.61%
- **Throughput (DeepInsight + CNN)**: 411 flussi/s
- **Latenza media**: 2430.78 µs/flusso

## 2. Prestazioni per Macro-Categoria
| Macro-Categoria | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Benign** | 67.77% | 69.29% | 0.6852 | 6,229 |
| **Botnet** | 100.00% | 99.98% | 0.9999 | 5,000 |
| **Brute_Force** | 76.72% | 95.07% | 0.8491 | 10,000 |
| **DoS_DDoS** | 97.99% | 89.48% | 0.9354 | 27,544 |
| **Infiltration** | 50.40% | 47.82% | 0.4908 | 3,948 |
| **Web_Attacks** | 74.17% | 100.00% | 0.8517 | 178 |