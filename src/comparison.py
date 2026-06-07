"""Confronto fra la connettività stimata dal DCM e la struttura appresa dalla rete PC.

Le due fasi precedenti hanno affrontato lo stesso segnale BOLD (V1, V5, SPC)
con approcci agli antipodi:

- il **DCM** (Fase 2) riceve un'ipotesi di connettività dichiarata e l'intero
  disegno sperimentale (Photic/Motion/Attention), e stima i parametri liberi
  di quella struttura;
- la **rete di predictive coding** (Fase 3) non riceve né l'ipotesi né il
  disegno: osserva solo il segnale di V1 e deve inferire da sola sia gli stati
  di V5/SPC sia i pesi che li collegano.

Il confronto si articola su due piani, dichiarati esplicitamente nel docstring
di `predictive_coding.PredictiveCodingNetwork` (che descrive perché ciascun
peso PC è stato progettato come analogo di una specifica voce del DCM):

1. **Struttura**: i quattro pesi liberi della rete PC che giocano un ruolo
   "forward"/"backward" (E1, E2, D1, D2) vengono accostati alle quattro
   connessioni intrinseche libere del DCM (A) con il ruolo corrispondente —
   stesso numero di parametri, stessa gerarchia V1 -> V5 -> SPC.
2. **Rappresentazioni**: gli stati latenti che la rete PC ha "scoperto" per
   V5 e SPC vengono confrontati con i segnali BOLD osservati in quelle stesse
   regioni (mai visti dalla rete durante il training) — la domanda al cuore
   del progetto: una rete che impara da zero arriva a rappresentazioni che
   somigliano all'attività reale delle aree che dovrebbe modellare?
"""

import json

import numpy as np
import pandas as pd

import config
from src import utils

DCM_RESULTS_DIR = config.PROCESSED_DATA_DIR / "dcm"
PC_RESULTS_DIR = config.PROCESSED_DATA_DIR / "pc"
RESULTS_DIR = config.PROCESSED_DATA_DIR / "comparison"

# Coppie dichiarate esplicitamente fra voci del DCM e pesi della rete PC,
# secondo i ruoli analoghi descritti in `predictive_coding.py`:
#   - connessioni "forward" del DCM (A)  <-> pesi bottom-up guidati dall'errore (E)
#   - connessioni "backward" del DCM (A) <-> pesi generativi top-down (D)
# Le autoconnessioni del DCM sono fisse (A_self = -1, non stimate), quindi non
# hanno un confronto diretto con le dinamiche ricorrenti apprese (R1, R2) della
# rete PC: lo notiamo nell'interpretazione, non in questa tabella.
#
# `dcm_indices` sono indici (riga, colonna) della matrice A: A[i, j] è la forza
# della connessione dalla regione j alla regione i (vedi dx = A @ x in
# `dcm_forward.simulate_dcm`).
CONNECTION_PAIRS = [
    {"ruolo": "forward V1 -> V5", "dcm_indices": (1, 0), "pc_weight": "E1"},
    {"ruolo": "forward V5 -> SPC", "dcm_indices": (2, 1), "pc_weight": "E2"},
    {"ruolo": "backward V5 -> V1", "dcm_indices": (0, 1), "pc_weight": "D1"},
    {"ruolo": "backward SPC -> V5", "dcm_indices": (1, 2), "pc_weight": "D2"},
]


def _load_json(path):
    with open(path) as f:
        return json.load(f)


def _connection_table(dcm_fit, pc_fit):
    """Accosta ogni connessione libera del DCM al peso PC dichiarato come analogo."""
    A = np.array(dcm_fit["A"])
    weights = pc_fit["weights"]
    return [
        {
            "ruolo": pair["ruolo"],
            "dcm_valore": float(A[pair["dcm_indices"]]),
            "pc_peso": pair["pc_weight"],
            "pc_valore": float(weights[pair["pc_weight"]]),
        }
        for pair in CONNECTION_PAIRS
    ]


def _structural_agreement(table):
    """Quanto i segni concordano fra le coppie DCM/PC accostate.

    Con sole 4 coppie, una correlazione fra i valori sarebbe un indicatore
    troppo rumoroso per essere informativo (l'incertezza su r, con n=4, copre
    quasi l'intero intervallo [-1, 1]): il segno — concorde o discorde, una
    domanda binaria per coppia — resta l'unico indizio descrittivo che si può
    riportare onestamente a questa scala.
    """
    dcm_values = np.array([row["dcm_valore"] for row in table])
    pc_values = np.array([row["pc_valore"] for row in table])
    return {
        "n_coppie": len(table),
        "segni_concordanti": int(np.sum(np.sign(dcm_values) == np.sign(pc_values))),
    }


def _representation_similarity(series):
    """Confronta le rappresentazioni "scoperte" dalla rete PC con i segnali osservati.

    Le stesse diagnostiche già esplorate interattivamente in
    `03_predictive_coding_results.ipynb`, qui salvate come parte del confronto
    formale: se la rete avesse appreso una vera gerarchia, ci aspetteremmo che
    h_V5 somigli al segnale osservato di V5 (più che al solo V1) e che h_V5 e
    h_SPC siano fra loro distinguibili.
    """

    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1])

    def r_squared_linear(y, x):
        design = np.vstack([x, np.ones(len(x))]).T
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        residual = y - design @ coef
        return float(1.0 - np.var(residual) / np.var(y))

    v1 = series["observed_V1"].to_numpy()
    return {
        "corr_h_v5_con_v5_osservato": corr(series["h_V5"], series["observed_V5"]),
        "corr_h_spc_con_spc_osservato": corr(series["h_SPC"], series["observed_SPC"]),
        "corr_h_v5_con_h_spc": corr(series["h_V5"], series["h_SPC"]),
        "r2_h_v5_spiegato_da_v1": r_squared_linear(series["h_V5"].to_numpy(), v1),
        "r2_h_spc_spiegato_da_v1": r_squared_linear(series["h_SPC"].to_numpy(), v1),
    }


def compare_connectivity():
    """Confronta la connettività stimata dal DCM con la struttura appresa dalla rete PC.

    Salva il confronto in `data/processed/comparison/comparison.json`, da cui
    il notebook `04_comparison_analysis.ipynb` leggerà per la visualizzazione
    e l'interpretazione finale.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[comparison] Carico le stime salvate di DCM e Predictive Coding...")
    dcm_fit = _load_json(DCM_RESULTS_DIR / "real_fit.json")
    pc_fit = _load_json(PC_RESULTS_DIR / "fit.json")
    pc_series = pd.read_csv(PC_RESULTS_DIR / "inferred_series.csv")

    table = _connection_table(dcm_fit, pc_fit)
    agreement = _structural_agreement(table)
    similarity = _representation_similarity(pc_series)

    B_attention = np.array(dcm_fit["B"][2])
    C = np.array(dcm_fit["C"])

    result = {
        "connection_table": table,
        "structural_agreement": agreement,
        "representation_similarity": similarity,
        "dcm_only": {
            "attention_modulation_V1_to_V5": float(B_attention[1, 0]),
            "driving_input_Photic_to_V1": float(C[0, 0]),
        },
    }
    utils.save_json(result, RESULTS_DIR / "comparison.json")

    print(
        f"[comparison] Coppie strutturali confrontate: {agreement['n_coppie']}, "
        f"segni concordanti: {agreement['segni_concordanti']}/{agreement['n_coppie']} "
        "(con solo 4 coppie, il segno è l'unico indizio descrittivo onesto a questa scala)"
    )
    print(
        "[comparison] Rappresentazioni 'scoperte' dalla rete PC: "
        f"corr(h_V5, V5 osservato) = {similarity['corr_h_v5_con_v5_osservato']:.3f}, "
        f"corr(h_V5, h_SPC) = {similarity['corr_h_v5_con_h_spc']:.3f}, "
        f"R²(h_V5 spiegato dal solo V1) = {similarity['r2_h_v5_spiegato_da_v1']:.3f}"
    )
    print(f"[comparison] Risultati salvati in {RESULTS_DIR / 'comparison.json'}")
