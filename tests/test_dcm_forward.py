"""Sanity check sul modello generativo del DCM (src/dcm_forward.py).

Non testano l'accuratezza scientifica del modello (per quella serve la
validazione su dati simulati in `src/dcm_inversion.fit_dcm`), ma le proprietà
strutturali di base che il resto della pipeline dà per scontate: stabilità
numerica, forma degli output, coerenza tra le trasformazioni di parametri.
"""

import numpy as np
import pytest

from src import dcm_forward as dcm


def test_params_matrices_roundtrip():
    """params_to_matrices e matrices_to_params devono essere operazioni inverse."""
    rng = np.random.default_rng(0)
    theta = rng.normal(0, 0.3, dcm.n_free_params())

    A, B, C = dcm.params_to_matrices(theta)
    recovered = dcm.matrices_to_params(A, B, C)

    np.testing.assert_allclose(recovered, theta)


def test_params_to_matrices_respects_masks():
    """Le posizioni non libere devono restare a zero (o al valore fisso delle autoconnessioni)."""
    theta = np.ones(dcm.n_free_params())
    A, B, C = dcm.params_to_matrices(theta)

    assert np.all(A[~dcm.CONNECTIVITY_HYPOTHESIS["A_mask"] & ~np.eye(3, dtype=bool)] == 0.0)
    assert np.all(np.diag(A) == dcm.CONNECTIVITY_HYPOTHESIS["A_self"])
    for mask, Bj in zip(dcm.CONNECTIVITY_HYPOTHESIS["B_masks"], B):
        assert np.all(Bj[~mask] == 0.0)
    assert np.all(C[~dcm.CONNECTIVITY_HYPOTHESIS["C_mask"]] == 0.0)


def test_simulate_dcm_zero_input_stays_at_rest():
    """Senza input né attività neurale, il sistema resta nello stato di riposo (BOLD ~ 0)."""
    A, B, C = dcm.params_to_matrices(np.zeros(dcm.n_free_params()))
    U = np.zeros((50, 3))

    bold = dcm.simulate_dcm(A, B, C, U, dt=0.2)

    assert np.allclose(bold, 0.0, atol=1e-8)


def test_simulate_dcm_is_finite_and_bounded():
    """Per parametri tipici, la simulazione non deve produrre NaN/Inf né valori implausibili."""
    rng = np.random.default_rng(1)
    theta = rng.normal(0, 0.3, dcm.n_free_params())
    A, B, C = dcm.params_to_matrices(theta)

    U = (rng.random((200, 3)) > 0.7).astype(float)
    bold = dcm.simulate_dcm(A, B, C, U, dt=0.2)

    assert np.all(np.isfinite(bold))
    # Variazioni BOLD fisiologicamente plausibili: l'ordine di grandezza atteso
    # è di pochi punti percentuali (non ±1000%, che indicherebbe un'instabilità).
    assert np.all(np.abs(bold) < 1.0)


def test_simulate_dcm_output_shape():
    A, B, C = dcm.params_to_matrices(np.zeros(dcm.n_free_params()))
    U = np.zeros((37, 3))

    bold = dcm.simulate_dcm(A, B, C, U, dt=0.2)

    assert bold.shape == (37, 3)


def test_build_driving_inputs_shape_and_range():
    design = {
        "names": ["Stationary", "No Attention", "Attention"],
        "onsets": [[0], [10], [20]],
        "durations": [[5], [5], [5]],
    }
    n_scans = 30
    micro_bins = 4

    U, dt = dcm.build_driving_inputs(design, n_scans, tr=2.0, micro_bins=micro_bins)

    assert U.shape == (n_scans * micro_bins, 3)
    assert dt == pytest.approx(2.0 / micro_bins)
    assert set(np.unique(U)).issubset({0.0, 1.0})

    # Photic deve essere attivo durante tutti e tre i blocchi (Stationary incluso)
    assert U[0 * micro_bins, 0] == 1.0
    # Motion deve essere attivo solo nei blocchi di movimento (non in Stationary)
    assert U[0 * micro_bins, 1] == 0.0
    assert U[10 * micro_bins, 1] == 1.0
    # Attention deve essere attivo solo nel blocco "Attention"
    assert U[10 * micro_bins, 2] == 0.0
    assert U[20 * micro_bins, 2] == 1.0
