"""Generazione di segnali BOLD sintetici con connettività nota, per validare il DCM.

Prima di stimare la connettività sui dati reali, generiamo dati sintetici a
partire da parametri "veri" noti (entro la stessa ipotesi di connettività
sparsa usata dall'inversione) e verifichiamo che l'ottimizzazione li recuperi
correttamente. È un terreno di debug controllato: se il modello e
l'inversione non funzionano qui, di certo non funzioneranno sui dati reali.
"""

import numpy as np

import config
from src import data_loading, dcm_forward

# Parametri "veri" usati per generare i dati simulati, nello stesso ordine
# prodotto da `dcm_forward.matrices_to_params` (4 connessioni intrinseche
# V1<->V5, V5<->SPC; 1 modulazione attenzionale di V1->V5; 1 input Photic->V1).
# Sono valori illustrativi (non stimati da dati reali), scelti per dare un
# sistema stabile e una risposta BOLD di ampiezza realistica.
GROUND_TRUTH_PARAMS = np.array(
    [
        0.40,  # A: V5 -> V1
        0.30,  # A: V1 -> V5
        0.35,  # A: SPC -> V5
        0.25,  # A: V5 -> SPC
        0.30,  # B[Attention]: V1 -> V5
        1.00,  # C: Photic -> V1
    ]
)

NOISE_STD = 0.003


def simulate_bold_signal(seed=0, noise_std=NOISE_STD, micro_bins=16):
    """Genera una serie temporale BOLD sintetica con connettività nota.

    Returns
    -------
    noisy_bold : ndarray (n_scans, n_regions)
        Serie temporale BOLD simulata, campionata a TR e con rumore additivo.
    ground_truth : dict
        Contiene i parametri liberi e le matrici A, B, C usate per generarla,
        così da poter confrontare la stima recuperata con la "verità nota".
    """
    rng = np.random.default_rng(seed)

    design = data_loading.load_experimental_design()
    U, dt = dcm_forward.build_driving_inputs(design, config.N_SCANS, config.TR_SECONDS, micro_bins)

    A, B, C = dcm_forward.params_to_matrices(GROUND_TRUTH_PARAMS)
    bold_micro = dcm_forward.simulate_dcm(A, B, C, U, dt)

    # Sotto-campiona dalla risoluzione fine (microtime) a quella di scansione,
    # prendendo l'ultimo campione "fine" di ciascun TR.
    bold_scans = bold_micro[micro_bins - 1 :: micro_bins]

    noisy_bold = bold_scans + rng.normal(0.0, noise_std, bold_scans.shape)

    ground_truth = {"theta": GROUND_TRUTH_PARAMS, "A": A, "B": B, "C": C}
    return noisy_bold, ground_truth
