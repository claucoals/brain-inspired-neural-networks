"""Modello generativo del DCM: equazioni di stato neurali + modello emodinamico di Balloon.

Il modello combina due livelli (Friston, Harrison & Penny, 2003; Friston,
Mechelli, Turner & Price, 2000):

1. Equazioni di stato neurali bilineari:
       dx/dt = (A + sum_j u_j(t) * B_j) @ x + C @ u(t)
   dove A è la connettività intrinseca, B_j la modulazione indotta
   dall'input j-esimo, e C i pesi degli input "driving".

2. Modello emodinamico di Balloon, che converte l'attività neurale x di
   ciascuna regione nel segnale BOLD osservato, tramite quattro stati
   (s, f, v, q) e i parametri standard riportati in letteratura.
"""

import numpy as np

# Parametri emodinamici standard del modello di Balloon
# (Friston, Mechelli, Turner & Price, 2000; Stephan et al., 2007).
# In questa implementazione semplificata li teniamo fissi (nel DCM completo
# vengono anch'essi stimati, con priori informativi).
HEMO_PARAMS = {
    "kappa": 0.65,  # tasso di decadimento del segnale vasodilatatorio (1/s)
    "gamma": 0.41,  # tasso di autoregolazione dipendente dal flusso (1/s)
    "tau": 0.98,    # tempo di transito emodinamico (s)
    "alpha": 0.32,  # esponente di rigidità dei vasi (Grubb)
    "E0": 0.34,     # frazione di estrazione di ossigeno a riposo
    "V0": 0.02,     # frazione di volume sanguigno venoso a riposo
}

# Ipotesi di connettività usata sia per generare i dati simulati (Fase 2,
# validazione) sia per vincolare la stima sui dati reali: una semplificazione
# della gerarchia visiva V1 <-> V5 <-> SPC, in cui:
#   - le connessioni intrinseche libere sono quelle tra regioni vicine nella
#     gerarchia (V1<->V5, V5<->SPC), con autoconnessioni fisse (decadimento);
#   - l'input "Attention" modula la connessione diretta V1 -> V5;
#   - l'input "Photic" guida (driving input) la sola V1.
# Non è una replica esatta dell'analisi pubblicata in SPM, ma un'ipotesi
# sparsa e dichiarata esplicitamente — esattamente come si specifica un DCM:
# non si stimano tutte le connessioni possibili, solo quelle ipotizzate.
ROI_INDEX = {"V1": 0, "V5": 1, "SPC": 2}
INPUT_INDEX = {"Photic": 0, "Motion": 1, "Attention": 2}

CONNECTIVITY_HYPOTHESIS = {
    "A_mask": np.array(
        [
            [0, 1, 0],  # V1  riceve da: V5
            [1, 0, 1],  # V5  riceve da: V1, SPC
            [0, 1, 0],  # SPC riceve da: V5
        ],
        dtype=bool,
    ),
    "A_self": -1.0,  # autoconnessioni fisse (garantiscono stabilità/decadimento)
    "B_masks": [
        np.zeros((3, 3), dtype=bool),  # Photic: nessuna modulazione
        np.zeros((3, 3), dtype=bool),  # Motion: nessuna modulazione (semplificazione)
        np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0]], dtype=bool),  # Attention: V1 -> V5
    ],
    "C_mask": np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=bool),  # Photic -> V1
}


def _bold_constants(E0):
    """Coefficienti dell'equazione di osservazione BOLD (Friston et al., 2000)."""
    k1 = 7 * E0
    k2 = 2.0
    k3 = 2 * E0 - 0.2
    return k1, k2, k3


def params_to_matrices(theta, hypothesis=CONNECTIVITY_HYPOTHESIS):
    """Espande un vettore di parametri liberi nelle matrici complete A, B, C.

    Solo le posizioni indicate dalle maschere booleane dell'ipotesi di
    connettività sono parametri liberi; le altre restano a zero (nessuna
    connessione/modulazione) o al valore fisso delle autoconnessioni.
    """
    A_mask = hypothesis["A_mask"]
    n_regions = A_mask.shape[0]

    A = np.eye(n_regions) * hypothesis["A_self"]
    idx = 0

    n_free = A_mask.sum()
    A[A_mask] = theta[idx : idx + n_free]
    idx += n_free

    B = []
    for mask in hypothesis["B_masks"]:
        Bj = np.zeros(mask.shape)
        n_free = mask.sum()
        Bj[mask] = theta[idx : idx + n_free]
        idx += n_free
        B.append(Bj)

    C_mask = hypothesis["C_mask"]
    C = np.zeros(C_mask.shape)
    n_free = C_mask.sum()
    C[C_mask] = theta[idx : idx + n_free]
    idx += n_free

    return A, B, C


def matrices_to_params(A, B, C, hypothesis=CONNECTIVITY_HYPOTHESIS):
    """Operazione inversa di `params_to_matrices`: estrae il vettore dei parametri liberi."""
    parts = [A[hypothesis["A_mask"]]]
    for mask, Bj in zip(hypothesis["B_masks"], B):
        parts.append(Bj[mask])
    parts.append(C[hypothesis["C_mask"]])
    return np.concatenate(parts)


def n_free_params(hypothesis=CONNECTIVITY_HYPOTHESIS):
    """Numero di parametri liberi definiti da un'ipotesi di connettività."""
    return (
        hypothesis["A_mask"].sum()
        + sum(mask.sum() for mask in hypothesis["B_masks"])
        + hypothesis["C_mask"].sum()
    )


def build_driving_inputs(design, n_scans, tr, micro_bins=16):
    """Costruisce la matrice degli input sperimentali U a risoluzione fine (microtime).

    Combina le tre condizioni a blocchi del dataset (Stationary, No Attention,
    Attention) nei tre input "classici" del DCM per questo paradigma:

    - **Photic**: stimolazione visiva presente (driving input in V1) — attivo
      in tutti i blocchi sperimentali (i punti sono visibili, fermi o in
      movimento), assente nella fissazione di base;
    - **Motion**: i punti si muovono — attivo nei blocchi "No Attention" e
      "Attention";
    - **Attention**: il soggetto presta attenzione al movimento — attivo solo
      nel blocco "Attention".

    Returns
    -------
    U : ndarray, shape (n_scans * micro_bins, 3)
        Input campionati a risoluzione fine, colonne [Photic, Motion, Attention].
    dt : float
        Passo di integrazione in secondi (tr / micro_bins).
    """
    onset_map = dict(zip(design["names"], zip(design["onsets"], design["durations"])))

    photic = np.zeros(n_scans)
    motion = np.zeros(n_scans)
    attention = np.zeros(n_scans)

    for name in ("Stationary", "No Attention", "Attention"):
        onsets, durations = onset_map[name]
        duration = durations[0]
        for onset in onsets:
            photic[onset : onset + duration] = 1.0
            if name in ("No Attention", "Attention"):
                motion[onset : onset + duration] = 1.0
            if name == "Attention":
                attention[onset : onset + duration] = 1.0

    u_scans = np.stack([photic, motion, attention], axis=1)
    U = np.repeat(u_scans, micro_bins, axis=0)
    dt = tr / micro_bins
    return U, dt


def simulate_dcm(A, B, C, U, dt, hemo_params=None):
    """Integra (Eulero esplicito) il sistema neurale + emodinamico nel tempo.

    Parameters
    ----------
    A : ndarray (n_regions, n_regions)
        Connettività intrinseca.
    B : list of ndarray (n_regions, n_regions)
        Matrici di modulazione, una per ciascun input.
    C : ndarray (n_regions, n_inputs)
        Pesi degli input "driving".
    U : ndarray (n_timepoints, n_inputs)
        Input sperimentali campionati a passo `dt`.
    dt : float
        Passo di integrazione, in secondi.
    hemo_params : dict, opzionale
        Parametri emodinamici (default: HEMO_PARAMS).

    Returns
    -------
    bold : ndarray (n_timepoints, n_regions)
        Segnale BOLD simulato (variazione frazionaria attorno al riposo).
    """
    if hemo_params is None:
        hemo_params = HEMO_PARAMS

    kappa, gamma = hemo_params["kappa"], hemo_params["gamma"]
    tau, alpha, E0, V0 = (hemo_params[k] for k in ("tau", "alpha", "E0", "V0"))
    k1, k2, k3 = _bold_constants(E0)
    inv_alpha = 1.0 / alpha

    n_regions = A.shape[0]
    n_timepoints = U.shape[0]

    x = np.zeros(n_regions)
    s = np.zeros(n_regions)
    f = np.ones(n_regions)
    v = np.ones(n_regions)
    q = np.ones(n_regions)

    bold = np.zeros((n_timepoints, n_regions))

    for t in range(n_timepoints):
        u = U[t]

        modulation = np.zeros((n_regions, n_regions))
        for u_j, B_j in zip(u, B):
            if u_j != 0.0:
                modulation = modulation + u_j * B_j
        dx = (A + modulation) @ x + C @ u

        ds = x - kappa * s - gamma * (f - 1.0)
        df = s
        dv = (f - v**inv_alpha) / tau
        dq = (f * (1.0 - (1.0 - E0) ** (1.0 / f)) / E0 - v ** (inv_alpha - 1.0) * q) / tau

        x = x + dt * dx
        s = s + dt * ds
        # f, v, q compaiono con esponenti frazionari: durante l'ottimizzazione
        # parametri instabili potrebbero spingerli sotto zero, producendo NaN.
        # Le manteniamo positive come salvaguardia numerica.
        f = np.maximum(f + dt * df, 1e-3)
        v = np.maximum(v + dt * dv, 1e-3)
        q = np.maximum(q + dt * dq, 1e-3)

        bold[t] = V0 * (k1 * (1.0 - q) + k2 * (1.0 - q / v) + k3 * (1.0 - v))

    return bold
