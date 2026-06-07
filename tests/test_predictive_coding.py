"""Sanity check sulla rete di predictive coding (src/predictive_coding.py).

Come in `test_dcm_forward.py`, non testano l'accuratezza scientifica della
rete (per quella serve l'addestramento e l'analisi in
`pc_training.train_pc_network` / notebook 03), ma le proprietà strutturali di
base che il resto della pipeline dà per scontate: forma e finitezza degli
output, flusso del gradiente verso tutti i pesi, comportamento a riposo.
"""

import pytest
import torch

from src.predictive_coding import PredictiveCodingNetwork


def test_forward_output_shapes_and_finiteness():
    net = PredictiveCodingNetwork(seed=0)
    x_v1 = torch.randn(50)

    out = net(x_v1)

    for key in ("h_v5", "h_spc", "pred_v1", "pred_v5", "err_v1", "err_v5"):
        assert out[key].shape == (50,)
        assert torch.isfinite(out[key]).all()


def test_zero_input_and_zero_weights_stay_at_rest():
    """Senza ingresso né pesi, gli stati latenti restano a zero (predizioni ed errori inclusi)."""
    net = PredictiveCodingNetwork(seed=0)
    with torch.no_grad():
        for name in ("D1", "D2", "E1", "E2", "R1", "R2"):
            getattr(net, name).zero_()

    out = net(torch.zeros(20))

    for key in ("h_v5", "h_spc", "pred_v1", "pred_v5", "err_v1", "err_v5"):
        assert torch.allclose(out[key], torch.zeros(20))


def test_free_energy_gradient_reaches_all_parameters():
    """La perdita (somma degli errori di predizione) deve propagare il gradiente a tutti i sei pesi."""
    net = PredictiveCodingNetwork(seed=1)
    x_v1 = torch.randn(30)

    loss = net.free_energy(net(x_v1))
    loss.backward()

    for name in ("D1", "D2", "E1", "E2", "R1", "R2"):
        grad = getattr(net, name).grad
        assert grad is not None
        assert torch.isfinite(grad)
        assert grad != 0.0


def test_weights_dict_matches_parameters():
    net = PredictiveCodingNetwork(seed=2)
    weights = net.weights_dict()

    assert set(weights.keys()) == {"D1", "D2", "E1", "E2", "R1", "R2"}
    for name, value in weights.items():
        assert value == pytest.approx(float(getattr(net, name).detach()))
