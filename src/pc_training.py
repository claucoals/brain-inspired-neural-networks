"""Training della rete di predictive coding sulle stesse serie temporali BOLD del DCM.

Alleniamo la rete a minimizzare la somma degli errori di predizione bottom-up
(`PredictiveCodingNetwork.free_energy`, vedi `src/predictive_coding.py`) su
tutta la sequenza osservata, con backpropagation through time — proprio come
il DCM viene adattato alla serie temporale intera (nessuna suddivisione
train/validation: con un'unica registrazione fortemente autocorrelata, la
suddivisione introdurrebbe più ambiguità metodologica di quanta rigore
aggiungerebbe, ed è anche il modo in cui SPM stesso adatta un DCM).

Il flusso (`train_pc_network`) allena la rete sul segnale osservato di V1,
poi salva su disco: i pesi appresi, la curva della perdita, e le serie
temporali inferite/previste — da cui il notebook
`03_predictive_coding_results.ipynb` leggerà per la visualizzazione e per il
confronto fra rappresentazioni "scoperte" e segnali BOLD osservati di V5/SPC.
"""

import numpy as np
import pandas as pd
import torch

import config
from src import predictive_coding, utils

RESULTS_DIR = config.PROCESSED_DATA_DIR / "pc"

N_EPOCHS = 2000
LEARNING_RATE = 1e-2


def _load_signals():
    """Carica le serie BOLD delle tre ROI in variazione frazionaria attorno alla media.

    Stessa trasformazione usata da `dcm_inversion` per confrontare i segnali
    osservati con un modello la cui ampiezza rappresenta variazioni
    frazionarie attorno al riposo — qui serve a portare V1, V5 e SPC sulla
    stessa scala, così che i pesi appresi (e gli stati latenti inferiti) siano
    comparabili fra loro e con le rappresentazioni osservate.
    """
    raw = pd.read_csv(config.ROI_TIMESERIES_PATH).values
    return (raw - raw.mean(axis=0)) / raw.mean(axis=0)


def _train(n_epochs=N_EPOCHS, lr=LEARNING_RATE, seed=0):
    """Allena la rete PC sul segnale osservato di V1, restituendo rete e diagnostiche.

    Returns
    -------
    dict con la rete allenata (`net`), la cronologia della perdita
    (`loss_history`) e l'output dell'ultimo passo in avanti (`outputs`,
    tensori PyTorch — utile per ispezione interattiva, non salvato su disco).
    """
    torch.manual_seed(seed)

    signals = _load_signals()
    x = torch.tensor(signals, dtype=torch.float32)
    x_v1 = x[:, 0]

    net = predictive_coding.PredictiveCodingNetwork(seed=seed)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    loss_history = []
    for _ in range(n_epochs):
        optimizer.zero_grad()
        outputs = net(x_v1)
        loss = net.free_energy(outputs)
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.detach()))

    with torch.no_grad():
        final_outputs = net(x_v1)
        final_loss = float(net.free_energy(final_outputs))

    return {
        "net": net,
        "loss_history": loss_history,
        "final_loss": final_loss,
        "outputs": final_outputs,
        "observed": signals,
    }


def _save_results(result):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    utils.save_json(
        {
            "weights": result["net"].weights_dict(),
            "loss_history": result["loss_history"],
            "final_loss": result["final_loss"],
            "n_epochs": len(result["loss_history"]),
            "learning_rate": LEARNING_RATE,
        },
        RESULTS_DIR / "fit.json",
    )

    outputs = result["outputs"]
    series = pd.DataFrame(
        {
            "observed_V1": result["observed"][:, 0],
            "observed_V5": result["observed"][:, 1],
            "observed_SPC": result["observed"][:, 2],
            "h_V5": outputs["h_v5"].numpy(),
            "h_SPC": outputs["h_spc"].numpy(),
            "pred_V1": outputs["pred_v1"].numpy(),
            "pred_V5": outputs["pred_v5"].numpy(),
            "err_V1": outputs["err_v1"].numpy(),
            "err_V5": outputs["err_v5"].numpy(),
        }
    )
    series.to_csv(RESULTS_DIR / "inferred_series.csv", index=False)


def train_pc_network():
    """Esegue il flusso completo: training, salvataggio su disco, riepilogo a schermo.

    Salva i risultati in `data/processed/pc/` (`fit.json`, `inferred_series.csv`),
    da cui il notebook `03_predictive_coding_results.ipynb` leggerà per la
    visualizzazione e il confronto con i segnali osservati di V5/SPC.
    """
    print(f"[pc_training] Training della rete di predictive coding per {N_EPOCHS} epoche...")
    result = _train()
    _save_results(result)

    initial_loss = result["loss_history"][0]
    print(
        f"[pc_training] Training completato: perdita iniziale = {initial_loss:.4f}, "
        f"finale = {result['final_loss']:.4f}. Pesi appresi: {result['net'].weights_dict()}"
    )
    print(f"[pc_training] Risultati salvati in {RESULTS_DIR}/ (fit.json, inferred_series.csv)")
