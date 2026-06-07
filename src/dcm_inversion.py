"""Stima dei parametri di connettività del DCM a partire dai segnali BOLD osservati.

Semplificazione rispetto al Laplace variazionale usato in SPM (che stima
un'intera distribuzione a posteriori): qui cerchiamo una singola stima
puntuale minimizzando l'errore tra BOLD osservato e simulato, con una
penalità L2 sui parametri che agisce come un prior gaussiano centrato sullo
zero — un'approssimazione semplice ma concettualmente imparentata con
l'inferenza bayesiana alla base del DCM.

Il flusso (`fit_dcm`) prima valida l'inversione su dati simulati con
connettività nota, poi la applica ai dati reali.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import config
from src import data_loading, dcm_forward, simulate, utils

RESULTS_DIR = config.PROCESSED_DATA_DIR / "dcm"
PARAM_BOUNDS = (-3.0, 3.0)


def _to_percent_signal_change(y):
    """Converte un segnale BOLD grezzo in variazione frazionaria attorno alla propria media.

    Necessario perché il modello generativo produce un segnale che rappresenta
    una variazione frazionaria attorno al riposo (ampiezza ~1-5%), mentre i
    valori grezzi estratti dalle immagini sono in unità arbitrarie di intensità
    dello scanner (centinaia di unità).
    """
    mean = y.mean(axis=0)
    return (y - mean) / mean


def _loss(theta, U, dt, micro_bins, observed, prior_precision):
    A, B, C = dcm_forward.params_to_matrices(theta)
    bold_micro = dcm_forward.simulate_dcm(A, B, C, U, dt)
    bold_scans = bold_micro[micro_bins - 1 :: micro_bins]

    residual = (observed - bold_scans).ravel()
    data_term = np.sum(residual**2)
    prior_term = prior_precision * np.sum(theta**2)
    return data_term + prior_term


# Il segnale BOLD modellato ha ampiezza ridotta (variazioni frazionarie ~1-5%),
# quindi la somma dei residui al quadrato è dell'ordine di 1e-2, mentre
# sum(theta**2) è dell'ordine dell'unità: un prior_precision "ingenuo" come 1
# farebbe dominare il prior, schiacciando i parametri verso zero indipendentemente
# dai dati. Il valore di default sotto (1e-4) è stato scelto empiricamente
# confrontando il recupero dei parametri su dati simulati a diversi valori.


def estimate_connectivity(observed, tr=config.TR_SECONDS, micro_bins=16, prior_precision=1e-4, seed=0):
    """Stima i parametri liberi (A, B, C) minimizzando l'errore regolarizzato BOLD osservato/simulato.

    Parameters
    ----------
    observed : ndarray (n_scans, n_regions)
        Serie temporale BOLD osservata, già in variazione frazionaria (vedi
        `_to_percent_signal_change`).
    prior_precision : float
        Peso della penalità L2 sui parametri (più alto => stima più vicina a zero).

    Returns
    -------
    dict con le matrici stimate "A", "B", "C", il vettore "theta", la perdita
    finale "loss" e lo stato di convergenza dell'ottimizzatore.
    """
    n_scans = observed.shape[0]

    design = data_loading.load_experimental_design()
    U, dt = dcm_forward.build_driving_inputs(design, n_scans, tr, micro_bins)

    rng = np.random.default_rng(seed)
    n_params = dcm_forward.n_free_params()
    theta0 = rng.normal(0.0, 0.1, n_params)

    result = minimize(
        _loss,
        theta0,
        args=(U, dt, micro_bins, observed, prior_precision),
        method="L-BFGS-B",
        bounds=[PARAM_BOUNDS] * n_params,
        options={"maxiter": 200},
    )

    A, B, C = dcm_forward.params_to_matrices(result.x)
    return {
        "theta": result.x,
        "A": A,
        "B": B,
        "C": C,
        "loss": float(result.fun),
        "success": bool(result.success),
        "n_iter": int(result.nit),
    }


def _result_to_serializable(result):
    return {
        "theta": utils.to_serializable(result["theta"]),
        "A": utils.to_serializable(result["A"]),
        "B": utils.to_serializable(result["B"]),
        "C": utils.to_serializable(result["C"]),
        "loss": result["loss"],
        "success": result["success"],
        "n_iter": result["n_iter"],
    }


def fit_dcm():
    """Esegue il flusso completo: validazione su dati simulati, poi stima sui dati reali.

    Salva entrambi i risultati su disco (`data/processed/dcm/`) come JSON, da
    cui il notebook `02_dcm_results.ipynb` leggerà per la visualizzazione.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[dcm_inversion] Validazione su dati simulati con connettività nota...")
    simulated_bold, ground_truth = simulate.simulate_bold_signal()
    recovered = estimate_connectivity(simulated_bold)
    utils.save_json(
        {
            "ground_truth": {"theta": utils.to_serializable(ground_truth["theta"])},
            "recovered": _result_to_serializable(recovered),
        },
        RESULTS_DIR / "validation.json",
    )
    recovery_error = np.abs(recovered["theta"] - ground_truth["theta"]).mean()
    print(
        f"[dcm_inversion] Validazione completata: errore medio assoluto sui parametri "
        f"recuperati = {recovery_error:.4f} (loss finale = {recovered['loss']:.4f}). "
        f"Risultati in {RESULTS_DIR / 'validation.json'}"
    )

    print("[dcm_inversion] Stima sui dati reali (V1, V5, SPC)...")
    raw_observed = pd.read_csv(config.ROI_TIMESERIES_PATH).values
    observed = _to_percent_signal_change(raw_observed)
    real_fit = estimate_connectivity(observed)
    utils.save_json(_result_to_serializable(real_fit), RESULTS_DIR / "real_fit.json")
    print(
        f"[dcm_inversion] Stima completata (loss finale = {real_fit['loss']:.4f}). "
        f"Risultati in {RESULTS_DIR / 'real_fit.json'}"
    )
