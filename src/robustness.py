"""Controllo di robustezza: le conclusioni del confronto DCM-vs-PC dipendono
dagli iperparametri scelti per design o empiricamente?

Due numeri usati nel resto del progetto sono stati fissati così:

- `dcm_inversion.estimate_connectivity` usa `prior_precision=1e-4`, il peso
  della penalità L2 che funge da prior gaussiano sui parametri — scelto
  empiricamente confrontando il recupero dei parametri su dati simulati
  (vedi il commento in `dcm_inversion.py`);
- `predictive_coding.PredictiveCodingNetwork` usa `LEAK_V5=0.50`,
  `LEAK_SPC=0.10` — le costanti di tempo della gerarchia di scale temporali,
  scelte per design (V5 più "veloce" di SPC) entro un intervallo plausibile.

Entrambi sono dichiarati esplicitamente come tali nei rispettivi moduli — ma
restano fissi in tutte le esecuzioni della pipeline. Questo modulo risponde
alla domanda naturale che ne segue: le conclusioni qualitative del progetto
("il DCM recupera una connettività interpretabile" e "la rete PC collassa
nonostante il prior strutturale") sono un caso fortunato di quei valori
specifici, o si mantengono per un ventaglio ragionevole di alternative?

Per ciascun iperparametro, ripetiamo l'esperimento rilevante (DCM: inversione
su dati simulati a connettività nota; PC: training sui dati reali) per un
piccolo insieme di valori alternativi attorno al default — stesso seed, stessi
dati, stessa procedura: l'unica cosa che cambia è l'iperparametro sotto esame —
e registriamo la stessa diagnostica qualitativa già usata altrove
(`fit_dcm`/`compare_connectivity`) per giudicare il risultato.

Una nota onesta sul budget computazionale: lo sweep della rete PC allena per
`PC_SWEEP_EPOCHS=500` epoche anziché le 2000 della pipeline principale.
Un'ispezione diretta della curva di collasso (correlazione fra `h_V5` e
`h_SPC` nel tempo) mostra che il collasso emerge già entro le prime 250 epoche
e resta sostanzialmente stabile fino a 2000 (corr passa da ≈0.76 a 100 epoche
a ≈0.998 a 250, per poi restare ≈0.999 fino alla fine) — 500 epoche bastano
quindi a osservare il fenomeno qualitativo che ci interessa, a un quarto del
costo. Lo sweep DCM usa invece lo stesso budget (`maxiter=200`) della pipeline
principale: l'ottimizzatore L-BFGS-B converge in ~30 iterazioni indipendentemente
da `prior_precision`, quindi non c'è alcun risparmio da ottenere riducendolo.
"""

import numpy as np
import pandas as pd
import torch

import config
from src import dcm_inversion, pc_training, predictive_coding, simulate, utils

RESULTS_DIR = config.PROCESSED_DATA_DIR / "robustness"

# Valori di prior_precision attorno al default (1e-4) usato in dcm_inversion:
# un ordine di grandezza più piccolo e uno più grande.
DCM_PRIOR_PRECISION_VALUES = (1e-5, 1e-4, 1e-3)

# Coppie (LEAK_V5, LEAK_SPC) attorno al default (0.50, 0.10) usato in
# predictive_coding: variano sia il livello assoluto sia il rapporto di
# separazione delle scale temporali, mantenendo sempre il prior strutturale
# del progetto (V5 più "veloce" di SPC, LEAK_V5 > LEAK_SPC).
PC_LEAK_PAIRS = ((0.30, 0.10), (0.50, 0.10), (0.70, 0.05))

# Budget di epoche ridotto per lo sweep PC (vedi nota nel docstring del modulo).
PC_SWEEP_EPOCHS = 500


def _r_squared_linear(y, x):
    """R² di una regressione lineare semplice di `y` su `x` (stessa diagnostica di `comparison.py`)."""
    design = np.vstack([x, np.ones(len(x))]).T
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ coef
    return float(1.0 - np.var(residual) / np.var(y))


def _sweep_dcm_prior_precision(values=DCM_PRIOR_PRECISION_VALUES, seed=0):
    """Ripete l'inversione DCM su dati simulati a connettività nota, variando `prior_precision`.

    Stessi dati simulati e stesso seed di ottimizzazione per ogni valore: la
    diagnostica rilevante è se il recupero dei parametri (la validazione che
    `fit_dcm` esegue prima di stimare sui dati reali) resta buono — segni
    corretti, errore di recupero piccolo — anche per valori diversi dal
    default.
    """
    simulated_bold, ground_truth = simulate.simulate_bold_signal(seed=seed)

    rows = []
    for prior_precision in values:
        recovered = dcm_inversion.estimate_connectivity(simulated_bold, prior_precision=prior_precision, seed=seed)
        rows.append(
            {
                "prior_precision": prior_precision,
                "recovery_error": float(np.abs(recovered["theta"] - ground_truth["theta"]).mean()),
                "signs_match": int(np.sum(np.sign(recovered["theta"]) == np.sign(ground_truth["theta"]))),
                "n_params": int(len(ground_truth["theta"])),
                "loss": recovered["loss"],
            }
        )
    return rows


def _sweep_pc_leak_rates(pairs=PC_LEAK_PAIRS, n_epochs=PC_SWEEP_EPOCHS, seed=0):
    """Ripete il training della rete PC sui dati reali, variando (LEAK_V5, LEAK_SPC).

    Stessi dati, stesso seed di inizializzazione e stessa procedura di
    ottimizzazione per ogni coppia: la diagnostica rilevante è se la firma del
    collasso rappresentazionale (corr(h_V5, h_SPC) ≈ 1, R² di h_V5/h_SPC
    spiegato dal solo V1 ≈ 1) persiste anche quando la separazione fra le
    scale temporali dei due livelli è diversa da quella di default.
    """
    signals = pc_training._load_signals()
    x_v1 = torch.tensor(signals[:, 0], dtype=torch.float32)
    v1 = signals[:, 0]

    rows = []
    for leak_v5, leak_spc in pairs:
        torch.manual_seed(seed)
        net = predictive_coding.PredictiveCodingNetwork(seed=seed, leak_v5=leak_v5, leak_spc=leak_spc)
        optimizer = torch.optim.Adam(net.parameters(), lr=pc_training.LEARNING_RATE)
        for _ in range(n_epochs):
            optimizer.zero_grad()
            outputs = net(x_v1)
            loss = net.free_energy(outputs)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            outputs = net(x_v1)
            h_v5 = outputs["h_v5"].numpy()
            h_spc = outputs["h_spc"].numpy()
            final_loss = float(net.free_energy(outputs))

        rows.append(
            {
                "leak_v5": leak_v5,
                "leak_spc": leak_spc,
                "n_epochs": n_epochs,
                "final_loss": final_loss,
                "corr_h_v5_con_h_spc": float(np.corrcoef(h_v5, h_spc)[0, 1]),
                "r2_h_v5_spiegato_da_v1": _r_squared_linear(h_v5, v1),
                "r2_h_spc_spiegato_da_v1": _r_squared_linear(h_spc, v1),
            }
        )
    return rows


def _summarize(dcm_rows, pc_rows):
    """Un'unica riga di sintesi qualitativa per ciascuno sweep: il giudizio resta lo stesso ovunque?"""
    dcm_signs = [row["signs_match"] for row in dcm_rows]
    pc_corrs = [row["corr_h_v5_con_h_spc"] for row in pc_rows]
    return {
        "dcm_recupero_sempre_buono": all(row["signs_match"] == row["n_params"] for row in dcm_rows),
        "dcm_segni_corretti_min_max": [int(min(dcm_signs)), int(max(dcm_signs))],
        "pc_collasso_sempre_presente": all(corr > 0.99 for corr in pc_corrs),
        "pc_correlazione_min_max": [float(min(pc_corrs)), float(max(pc_corrs))],
    }


def run_robustness_check():
    """Esegue entrambi gli sweep, salva i risultati su disco, stampa un riepilogo.

    Salva in `data/processed/robustness/sweep.json` (parametri dello sweep,
    righe di entrambi gli sweep, sintesi qualitativa), da cui il notebook
    `04_comparison_analysis.ipynb` legge per la visualizzazione.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(
        f"[robustness] Sweep DCM: ripeto l'inversione su dati simulati per "
        f"prior_precision in {DCM_PRIOR_PRECISION_VALUES} (default usato altrove: 1e-4)..."
    )
    dcm_rows = _sweep_dcm_prior_precision()
    for row in dcm_rows:
        print(
            f"[robustness]   prior_precision={row['prior_precision']:.0e}: "
            f"errore di recupero = {row['recovery_error']:.4f}, "
            f"segni corretti = {row['signs_match']}/{row['n_params']}"
        )

    print(
        f"[robustness] Sweep Predictive Coding: ripeto il training (sui dati reali, "
        f"{PC_SWEEP_EPOCHS} epoche) per (LEAK_V5, LEAK_SPC) in {PC_LEAK_PAIRS} "
        f"(default usato altrove: (0.50, 0.10))..."
    )
    pc_rows = _sweep_pc_leak_rates()
    for row in pc_rows:
        print(
            f"[robustness]   (LEAK_V5={row['leak_v5']:.2f}, LEAK_SPC={row['leak_spc']:.2f}): "
            f"corr(h_V5, h_SPC) = {row['corr_h_v5_con_h_spc']:.3f}, "
            f"R²(h_V5 spiegato da V1) = {row['r2_h_v5_spiegato_da_v1']:.3f}"
        )

    summary = _summarize(dcm_rows, pc_rows)
    utils.save_json(
        {
            "parameters": {
                "dcm_prior_precision_values": list(DCM_PRIOR_PRECISION_VALUES),
                "pc_leak_pairs": [list(pair) for pair in PC_LEAK_PAIRS],
                "pc_sweep_epochs": PC_SWEEP_EPOCHS,
            },
            "dcm_sweep": dcm_rows,
            "pc_sweep": pc_rows,
            "summary": summary,
        },
        RESULTS_DIR / "sweep.json",
    )

    print(
        f"[robustness] Sintesi: il recupero DCM resta corretto su tutti i parametri "
        f"in ogni configurazione = {summary['dcm_recupero_sempre_buono']}; "
        f"il collasso PC (corr > 0.99) persiste in ogni configurazione = "
        f"{summary['pc_collasso_sempre_presente']}"
    )
    print(f"[robustness] Risultati salvati in {RESULTS_DIR / 'sweep.json'}")
