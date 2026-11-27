# Stadio 1: Filtraggio Binario per NIDS a Cascata (Benigno vs Malevolo)

Questo modulo costituisce il **Primo Stadio** dell'architettura NIDS a cascata (*Two-Stage Cascade NIDS*).

---

## 🏛️ Architettura a Cascata (Panoramica)

```
        Flussi di Rete Grezzi (CICFlowMeter / CIC-IDS2018)
                             │
                             ▼
  ┌─────────────────────────────────────────────────────────┐
  │              STADIO 1: FILTRO BINARIO ML                │
  │  (Decision Tree / Random Forest / Extra Trees /         │
  │             XGBoost / LightGBM)                         │
  └──────────────────────────┬──────────────────────────────┘
                             │
            ┌────────────────┴────────────────┐
            ▼                                 ▼
   [Traffico Benigno]                 [Traffico Malevolo]
  (Filtrato / Archiviato)         (Inoltrato al 2° Stadio)
                                              │
                                              ▼
                             ┌──────────────────────────────────┐
                             │       STADIO 2: CNN DEEP         │
                             │ Classificazione specifica        │
                             │ (DDoS, Botnet, Infiltration...)  │
                             └──────────────────────────────────┘
```

### Perché una struttura a cascata?
1. **Velocità di elaborazione di linea**: Il traffico di rete reale è composto per oltre il 90-99% da flussi benigni. I modelli ad albero di Machine Learning analizzano decine di migliaia di flussi al secondo con latenze nell'ordine dei microsecondi.
2. **Minimizzazione del carico computazionale sulla CNN**: Solo i flussi identificati come sospetti/malevoli vengono inoltrati alla rete neurale convoluzionale del Secondo Stadio, che richiede matrici 2D o rappresentazioni complesse e maggior consumo GPU.
3. **Priorità del Primo Stadio**: Massimizzare il **Recall della classe Malevola** (minimizzando i **False Negatives**, ovvero gli attacchi non intercettati). Un attacco scartato al primo stadio è perso per sempre; un falso allarme al primo stadio viene comunque esaminato e corretto dalla CNN al secondo stadio.

---

## 🤖 I 5 Algoritmi di Machine Learning Inclusi

1. **Decision Tree (`DecisionTreeClassifier`)**: Modello base ad altissimo throughput, interpretabile e a bassissima latenza di inferenza.
2. **Random Forest (`RandomForestClassifier`)**: Ensemble bagging che mitiga la varianza e resiste al rumore statistico dei flussi.
3. **Extra Trees (`ExtraTreesClassifier`)**: Ensemble con soglie di split estremamente randomizzate; velocizza il training e riduce l'overfitting su feature continue.
4. **XGBoost (`XGBClassifier`)**: Gradient boosting regolarizzato con split basati su istogrammi (`tree_method='hist'`), eccellente compromesso tra precisione e recall.
5. **LightGBM (`LGBMClassifier`)**: Gradient boosting con crescita *leaf-wise*, progettato per gestire dataset enormi (milioni di righe come CIC-IDS2018) con minimo utilizzo di memoria.

---

## 📁 Struttura della Cartella `stage1_binary_filter`

```
stage1_binary_filter/
├── __init__.py               # Esportazioni pubbliche del package
├── config.py                 # Iperparametri, pesi metriche, mappatura colonne
├── data_preprocessor.py      # Gestione CICFlowMeter/CIC-IDS2018, pulizia NaN/Inf, split
├── model_factory.py          # Factory per istanziare e configurare i 5 modelli
├── evaluator.py              # Benchmarking, metriche NIDS, classifica multi-criterio
├── cascade_filter.py         # Classe operativa per instradare benigno e malevolo verso la CNN
├── train_and_compare.py      # Script CLI principale di training, benchmark e salvataggio
├── test_pipeline.py          # Test unitari e di integrazione end-to-end
└── requirements.txt          # Dipendenze Python necessarie
```

---

## 🛠️ Pulizia Dati e Compatibilità CIC-IDS2018 / CICFlowMeter

Il modulo `FlowDataPreprocessor` gestisce in automatico le note complessità dei dati di flusso:
- **Armonizzazione colonne**: Eliminazione di spazi superflui e normalizzazione degli alias tra versioni (es. `Dst Port` vs `Destination Port`, `Flow Byts/s` vs `Flow Bytes/s`).
- **Prevenzione del Data Leakage**: Rimozione automatica delle feature non generalizzabili (`Flow ID`, `Src IP`, `Dst IP`, `Timestamp`, `SimillarHTTP`).
- **Valori Anomali**: Rimpiazzo di `Infinity`, `-Infinity`, `NaN` con strategie di imputazione basate sulla mediana calcolata rigorosamente solo sul training set.
- **Feature a Varianza Zero**: Esclusione di colonne costanti (es. `Bwd PSH Flags`, `Fwd URG Flags`).
- **Tracciamento Label per lo Stadio 2**: Le label binarie `(0=Benign, 1=Malicious)` vengono usate per l'addestramento, ma le label multi-classe originali degli attacchi vengono conservate per permettere alla CNN del 2° stadio di validare l'identificazione specifica.

---

## 📊 Metriche di Valutazione e Selezione del Vincitore

Il modulo `Stage1Evaluator` calcola:
- **Recall Malevolo (Detection Rate)**: $\frac{TP}{TP + FN}$ (*Metrica primaria*)
- **FNR (False Negative Rate)**: $\frac{FN}{TP + FN}$ (% di attacchi sfuggiti al filtro)
- **FPR (False Positive Rate)**: $\frac{FP}{TN + FP}$ (% di traffico benigno inoltrato inutilmente alla CNN)
- **Precision Malevolo & F1-Score**
- **Throughput (flussi/secondo) e Latenza ($\mu s$/flusso)**
- **ROC-AUC e PR-AUC**
- **Score Ponderato Multi-Criterio**:
  $$\text{Score} = 0.40 \cdot \text{Recall} + 0.25 \cdot \text{F1} + 0.15 \cdot \text{ROC\_AUC} + 0.10 \cdot \text{Throughput\_Norm} + 0.10 \cdot \text{Accuracy}$$

---

## 🚀 Guida all'Uso

### 1. Installazione dipendenze
```bash
pip install -r stage1_binary_filter/requirements.txt
```

### 2. Esecuzione Demo / Test Sintetico (senza dataset scaricato)
Per verificare immediatamente il funzionamento di tutti i moduli:
```bash
python -m stage1_binary_filter.train_and_compare --synthetic-demo --output-dir stage1_output
```

### 3. Addestramento e Comparazione su Dati Reali
```bash
python -m stage1_binary_filter.train_and_compare \
    --data-path "percorso/ai/tuoi/dati/*.csv" \
    --output-dir "stage1_output" \
    --threshold 0.40 \
    --sample-frac 0.20
```

### 4. Utilizzo del Filtro a Cascata nel Codice Python

```python
import pandas as pd
from stage1_binary_filter import CascadeFilter

# 1. Carica il filtro vincente addestrato
filter_nids = CascadeFilter.load("stage1_output/stage1_best_filter.joblib")

# 2. Ricevi flussi grezzi da CICFlowMeter
raw_incoming_flows = pd.read_csv("traffico_aziendale_catturato.csv")

# 3. Filtra il traffico
results = filter_nids.filter_traffic(raw_incoming_flows)

benign_traffic = results["benign_flows"]
malicious_traffic = results["stage2_malicious_flows"]

print(f"Flussi Benigni archiviati: {len(benign_traffic)}")
print(f"Flussi Malevoli inoltrati alla CNN (Stadio 2): {len(malicious_traffic)}")

# 4. Esporta i flussi malevoli per la CNN
filter_nids.export_for_stage2_cnn(malicious_traffic, "stage2_input/malicious_batch.csv")
```
