"""Funzioni di supporto condivise: salvataggio risultati, plotting, metriche."""

import json
from pathlib import Path

import numpy as np


def to_serializable(value):
    """Converte ricorsivamente array NumPy (anche annidati in liste) in liste JSON-serializzabili."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [to_serializable(v) for v in value]
    return value


def save_json(data: dict, path: Path):
    """Salva un dizionario di risultati in formato JSON, creando le cartelle necessarie."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
