"""Download del dataset SPM Attention ed estrazione delle serie temporali ROI.

Le ROI (V1, V5, SPC) sono definite come sfere centrate sulle coordinate MNI
documentate nel tutorial ufficiale SPM per il DCM (vedi config.ROI_COORDS),
dove sono state localizzate funzionalmente tramite contrasti GLM specifici.
Qui le usiamo direttamente come semplificazione, evitando di rieseguire il
GLM in Python.
"""

import urllib.request
import zipfile

import pandas as pd
import scipy.io as sio
from nilearn import image
from nilearn.maskers import NiftiSpheresMasker

from config import (
    ATTENTION_DATASET_URL,
    ATTENTION_RAW_DIR,
    RAW_DATA_DIR,
    ROI_COORDS,
    ROI_NAMES,
    ROI_SPHERE_RADIUS_MM,
    ROI_TIMESERIES_PATH,
)


def download_dataset():
    """Scarica e decomprime il dataset SPM 'Attention to Visual Motion' (~79 MB) se assente."""
    if ATTENTION_RAW_DIR.exists() and any(ATTENTION_RAW_DIR.iterdir()):
        print(f"[data_loading] Dataset già presente in {ATTENTION_RAW_DIR}, salto il download.")
        return

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DATA_DIR / "attention.zip"

    print(f"[data_loading] Scarico il dataset da {ATTENTION_DATASET_URL} ...")
    urllib.request.urlretrieve(ATTENTION_DATASET_URL, zip_path)

    print(f"[data_loading] Decomprimo in {ATTENTION_RAW_DIR} ...")
    ATTENTION_RAW_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(ATTENTION_RAW_DIR)

    zip_path.unlink()
    print("[data_loading] Download completato.")


def _dataset_root():
    """Risolve la cartella che contiene effettivamente i dati del dataset.

    Lo zip scaricato contiene una sottocartella 'attention/' annidata, quindi
    cerchiamo la cartella che contiene davvero 'functional', 'factors.mat', ecc.
    """
    if (ATTENTION_RAW_DIR / "functional").exists():
        return ATTENTION_RAW_DIR
    candidates = list(ATTENTION_RAW_DIR.rglob("functional"))
    if not candidates:
        raise FileNotFoundError(
            f"Cartella 'functional' non trovata in {ATTENTION_RAW_DIR}. "
            "Esegui prima `python main.py --step data` per scaricare il dataset."
        )
    return candidates[0].parent


def _load_functional_image():
    """Carica le immagini funzionali del dataset come un unico volume 4D."""
    functional_dir = _dataset_root() / "functional"
    img_files = sorted(
        f for pattern in ("*.nii", "*.nii.gz", "*.img") for f in functional_dir.glob(pattern)
    )
    if not img_files:
        raise FileNotFoundError(f"Nessuna immagine funzionale trovata in {functional_dir}")

    print(f"[data_loading] Trovate {len(img_files)} immagini funzionali in {functional_dir}")
    if len(img_files) == 1:
        return str(img_files[0])
    return image.concat_imgs([str(f) for f in img_files])


def extract_roi_timeseries():
    """Estrae le serie temporali BOLD per le ROI V1, V5, SPC e le salva in CSV."""
    func_img = _load_functional_image()

    masker = NiftiSpheresMasker(
        seeds=[ROI_COORDS[name] for name in ROI_NAMES],
        radius=ROI_SPHERE_RADIUS_MM,
        standardize=False,
        detrend=False,
    )
    timeseries = masker.fit_transform(func_img)

    df = pd.DataFrame(timeseries, columns=ROI_NAMES)
    ROI_TIMESERIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ROI_TIMESERIES_PATH, index=False)
    print(f"[data_loading] Serie temporali ROI salvate in {ROI_TIMESERIES_PATH} (shape={df.shape})")


def load_experimental_design():
    """Carica condizioni, onset e durate (in scansioni) dal file multi_condition.mat.

    Il dataset definisce tre condizioni a blocchi: Stationary, No Attention,
    Attention. Onset e durate sono espressi in numero di scansioni (TR).
    Questo disegno sarà la base per gli input "driving" del DCM (Fase 2).
    """
    design_path = _dataset_root() / "multi_condition.mat"
    mat = sio.loadmat(design_path)

    names = [str(name[0]) for name in mat["names"][0]]
    onsets = [onset.flatten().astype(int).tolist() for onset in mat["onsets"][0]]
    durations = [duration.flatten().astype(int).tolist() for duration in mat["durations"][0]]

    return {"names": names, "onsets": onsets, "durations": durations}
