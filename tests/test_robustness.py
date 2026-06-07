"""Sanity check sul controllo di robustezza (src/robustness.py).

Gli sweep veri e propri (`_sweep_dcm_prior_precision`, `_sweep_pc_leak_rates`)
ripetono più volte un'inversione DCM o un training PC — esattamente le stesse
operazioni pesanti, dipendenti dai dati scaricati/salvati su disco, che
`estimate_connectivity`/`train_pc_network`/`fit_dcm`/`compare_connectivity`
non sono direttamente testate altrove (vedi i rispettivi moduli): la loro
correttezza qualitativa si verifica eseguendo `python main.py --step
robustness` e ispezionando i risultati nel notebook 04, non in un test rapido.

Qui testiamo invece le uniche parti pure e indipendenti dai dati — le funzioni
di supporto che aggregano e giudicano i risultati degli sweep — con lo stesso
stile "strutturale" degli altri moduli: forma, finitezza, comportamento
qualitativo atteso su input sintetici di cui conosciamo la risposta corretta.
"""

import numpy as np
import pytest

from src import robustness


def test_r_squared_linear_distinguishes_signal_from_noise():
    """Una relazione lineare perfetta deve dare R² = 1; rumore indipendente, R² vicino a 0."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)

    y_linear = 2.0 * x - 0.5
    y_noise = rng.normal(size=200)

    assert robustness._r_squared_linear(y_linear, x) == pytest.approx(1.0, abs=1e-8)
    assert robustness._r_squared_linear(y_noise, x) < 0.1


def test_summarize_distinguishes_robust_from_fragile_patterns():
    """`_summarize` deve riconoscere quando un pattern (recupero DCM corretto, collasso PC)
    si mantiene identico in ogni configurazione testata, e quando invece varia."""
    n_params = 6

    robust_dcm = [{"signs_match": n_params, "n_params": n_params} for _ in range(3)]
    robust_pc = [{"corr_h_v5_con_h_spc": c} for c in (0.995, 0.999, 0.998)]
    robust_summary = robustness._summarize(robust_dcm, robust_pc)

    assert robust_summary["dcm_recupero_sempre_buono"] is True
    assert robust_summary["dcm_segni_corretti_min_max"] == [n_params, n_params]
    assert robust_summary["pc_collasso_sempre_presente"] is True
    assert robust_summary["pc_correlazione_min_max"][0] == pytest.approx(0.995)

    fragile_dcm = [{"signs_match": n_params, "n_params": n_params}, {"signs_match": n_params - 2, "n_params": n_params}]
    fragile_pc = [{"corr_h_v5_con_h_spc": c} for c in (0.995, 0.5)]
    fragile_summary = robustness._summarize(fragile_dcm, fragile_pc)

    assert fragile_summary["dcm_recupero_sempre_buono"] is False
    assert fragile_summary["dcm_segni_corretti_min_max"] == [n_params - 2, n_params]
    assert fragile_summary["pc_collasso_sempre_presente"] is False
    assert fragile_summary["pc_correlazione_min_max"] == [pytest.approx(0.5), pytest.approx(0.995)]
