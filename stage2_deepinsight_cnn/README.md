# Stadio 2: Trasformazione DeepInsight + Classificazione CNN

Questo modulo implementa il **Secondo Stadio** del NIDS a cascata.

## Architettura
1. **Ingresso dallo Stadio 1**: Riceve i flussi sospetti/malevoli che hanno superato la soglia dello Stadio 1 (`CascadeFilter`).
2. **DeepInsight (`pyDeepInsight`)**: Utilizza `LogScaler` e `ImageTransformer` (con t-SNE, PCA o KPCA) per proiettare le ~76 feature numeriche di flusso in una matrice immagine 2D `(3, H, W)` dove feature correlate occupano pixel adiacenti.
3. **CNN (`DeepInsightCNN` in PyTorch)**: Classifica l'immagine risultante nelle macro-categorie (`Attack_Category`: `DoS_DDoS`, `Brute_Force`, `Web_Attacks`, `Botnet`, `Infiltration`) ed è in grado di recuperare eventuali falsi positivi della Fase 1 (`Benign`).

## Utilizzo da CLI

### Addestramento sui flussi filtrati dallo Stadio 1
```bash
python -m stage2_deepinsight_cnn.train_stage2 --output-dir stage2_output --epochs 20 --image-size 32
```

### Demo rapida su dati sintetici
```bash
python -m stage2_deepinsight_cnn.train_stage2 --synthetic-demo --epochs 5 --output-dir stage2_demo_output
```

### Esecuzione dei test di integrazione
```bash
python -m unittest stage2_deepinsight_cnn.test_stage2
```
