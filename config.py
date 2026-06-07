"""Path e costanti condivise tra i moduli del progetto."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Dataset SPM "Attention to Visual Motion"
# https://www.fil.ion.ucl.ac.uk/spm/data/attention/
ATTENTION_DATASET_URL = "https://www.fil.ion.ucl.ac.uk/spm/download/data/attention/attention.zip"
ATTENTION_RAW_DIR = RAW_DATA_DIR / "attention"

# Regioni di interesse usate nel confronto DCM <-> Predictive Coding,
# ordinate secondo la gerarchia visiva V1 -> V5 -> SPC.
# Coordinate MNI (mm) e raggio della sfera: dal tutorial ufficiale SPM DCM
# (https://www.fil.ion.ucl.ac.uk/spm/docs/tutorials/dcm/dcm_fmri_first_level_gui/),
# dove ogni ROI è localizzata funzionalmente tramite un contrasto GLM specifico
# (V1: Photic, V5: Motion mascherato da Attention, SPC: Attention).
ROI_NAMES = ["V1", "V5", "SPC"]
ROI_COORDS = {
    "V1": (0, -93, 18),
    "V5": (-36, -87, -3),
    "SPC": (-27, -84, 36),
}
ROI_SPHERE_RADIUS_MM = 8

# Tempo di ripetizione (TR) e numero di scansioni del dataset
TR_SECONDS = 3.22
N_SCANS = 360

# Condizioni sperimentali (definite in factors.mat nel dataset originale):
# stat = stazionario, natt = movimento senza attenzione, att = movimento con attenzione
CONDITIONS = ["stat", "natt", "att"]

ROI_TIMESERIES_PATH = PROCESSED_DATA_DIR / "roi_timeseries.csv"
