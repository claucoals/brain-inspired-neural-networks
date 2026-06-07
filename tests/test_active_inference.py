"""Sanity check sulla demo di active inference (src/active_inference.py).

Come in `test_predictive_coding.py`, non testano l'accuratezza scientifica
della simulazione (per quella serve l'ispezione interattiva nel notebook
`05_active_inference_demo.ipynb`), ma le proprietà strutturali di base che il
resto della pipeline dà per scontate: forma e finitezza della traiettoria,
comportamento qualitativo dell'aggiornamento bayesiano della credenza, e
sensibilità della selezione dell'azione alla credenza corrente.
"""

import numpy as np

from src import active_inference as ai


def test_observation_precision_decreases_with_distance():
    """Osservare vicino allo stimolo deve essere più informativo che osservare lontano,
    e la precisione non deve mai scendere sotto il livello minimo previsto."""
    near = ai._observation_precision(0.0)
    far = ai._observation_precision(50.0)

    assert near > far
    assert np.isclose(near, ai.PRECISION_MAX)
    assert far >= ai.PRECISION_MIN
    assert np.isclose(far, ai.PRECISION_MIN, atol=1e-6)


def test_perceive_moves_belief_toward_observation_and_shrinks_uncertainty():
    """Una nuova osservazione precisa deve spostare la credenza verso di sé
    e ridurne l'incertezza (l'aggiornamento bayesiano pesato dalla precisione
    è la soluzione in forma chiusa della minimizzazione della free energy)."""
    agent = ai.ActiveInferenceAgent(prior_mean=0.0, prior_var=4.0)
    var_before = agent.var

    # Osservazione precisa (sguardo == credenza, quindi precisione massima) e lontana dalla credenza corrente.
    agent.perceive(observation=5.0, location=0.0)

    assert 0.0 < agent.mean < 5.0
    assert agent.var < var_before


def test_select_action_is_among_candidates_and_returns_consistent_components():
    agent = ai.ActiveInferenceAgent()
    action, components = agent.select_action(location=0.0)

    assert action in ai.ACTIONS
    assert set(components.keys()) == {"expected_free_energy", "epistemic_value", "pragmatic_cost"}
    assert np.isfinite(components["expected_free_energy"])
    assert components["pragmatic_cost"] == ai.ACTION_COST * action ** 2
    assert np.isclose(
        components["expected_free_energy"], -components["epistemic_value"] + components["pragmatic_cost"]
    )


def test_select_action_prefers_moving_toward_uncertain_belief_when_far_from_it():
    """Se l'agente crede che lo stimolo sia lontano dal proprio sguardo, l'azione scelta
    deve muoversi nella direzione della propria credenza (più vicino = più informativo),
    a meno che il costo di spostamento non la renda sconveniente."""
    agent = ai.ActiveInferenceAgent(prior_mean=10.0, prior_var=4.0, action_cost=0.0)

    action, _ = agent.select_action(location=0.0)

    assert action == max(ai.ACTIONS)


def test_higher_action_cost_makes_the_agent_move_less():
    """Un costo di spostamento più alto deve disincentivare il movimento, a parità di credenza."""
    cheap_agent = ai.ActiveInferenceAgent(prior_mean=10.0, prior_var=4.0, action_cost=0.0)
    expensive_agent = ai.ActiveInferenceAgent(prior_mean=10.0, prior_var=4.0, action_cost=10.0)

    cheap_action, _ = cheap_agent.select_action(location=0.0)
    expensive_action, _ = expensive_agent.select_action(location=0.0)

    assert abs(expensive_action) <= abs(cheap_action)


def test_run_simulation_output_shape_and_finiteness():
    trajectory = ai.run_simulation(n_steps=30, seed=1)

    expected_columns = {
        "step", "true_state", "location", "observation", "true_observation_precision",
        "belief_mean", "belief_std", "believed_observation_precision", "action",
        "expected_free_energy", "epistemic_value", "pragmatic_cost",
    }
    assert set(trajectory.columns) == expected_columns
    assert len(trajectory) == 30
    assert np.all(np.isfinite(trajectory.to_numpy(dtype=float)))
    assert trajectory["belief_std"].min() > 0.0
    assert set(trajectory["action"].unique()) <= set(ai.ACTIONS)


def test_active_agent_tracks_better_than_a_passive_one():
    """Sanity check end-to-end del comportamento emergente: un agente che seleziona
    le azioni minimizzando la free energy attesa deve restare, in media, più vicino
    allo stimolo (e avere una credenza più accurata) di un agente che non si muove mai."""
    rng = np.random.default_rng(ai.SEED)
    passive_agent = ai.ActiveInferenceAgent()
    true_state = 0.0
    location = 0.0
    passive_tracking_errors = []
    for _ in range(ai.N_STEPS):
        true_state = ai._step_environment(true_state, rng)
        observation, _ = ai._observe(true_state, location, rng)
        passive_agent.perceive(observation, location)
        passive_tracking_errors.append(abs(location - true_state))

    active_trajectory = ai.run_simulation()
    active_tracking_error = (active_trajectory["location"] - active_trajectory["true_state"]).abs().mean()

    assert active_tracking_error < np.mean(passive_tracking_errors)
