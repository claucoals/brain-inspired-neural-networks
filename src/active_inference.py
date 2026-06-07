"""Demo minimale di active inference: un agente che traccia uno stimolo dirigendo l'attenzione.

Le fasi precedenti hanno esplorato due facce della minimizzazione della
"free energy" sullo stesso segnale BOLD osservato:

- il **DCM** (Fase 2) la minimizza per inversione bayesiana guidata da
  un'ipotesi di connettività dichiarata;
- la rete di **Predictive Coding** (Fase 3) la minimizza per discesa del
  gradiente su un modello generativo neurale, aggiornando le proprie credenze
  per ridurre l'errore di predizione — ma resta un osservatore *passivo*:
  riceve una sequenza fissa e impara solo a predirla meglio.

Questa demo aggiunge la metà mancante: la **selezione dell'azione**. Un
agente minimale deve tracciare uno stimolo che si muove con un random walk,
scegliendo ad ogni istante dove dirigere la propria "attenzione"/sguardo. Non
è un'analisi sui dati fMRI del progetto — quel dataset è osservazionale (nessuna
azione può influenzare il segnale BOLD registrato), quindi l'active inference
non vi si può applicare direttamente. È invece un mondo giocattolo
autocontenuto, costruito apposta per chiudere concettualmente il cerchio:
cosa cambia quando un sistema che minimizza la free energy può anche *agire*
per modellare i propri input, e non solo subirli?

## Il modello del mondo

- **stato nascosto** `s_t`: posizione dello stimolo, un random walk
  (`s_t = s_{t-1} + rumore di processo`) — mai osservato direttamente;
- **posizione di campionamento** `loc_t`: dove l'agente dirige l'attenzione;
  ad ogni passo può spostarla di una piccola quantità (azioni in `ACTIONS`);
- **osservazione** `o_t`: una lettura rumorosa di `s_t`, la cui *precisione*
  decresce con la distanza `|s_t - loc_t|` (`_observation_precision`) — la
  versione minimale di un campo visivo/risoluzione attenzionale limitati:
  più l'agente guarda lontano dallo stimolo, più ciò che vede è sfocato.

## L'agente

Mantiene una credenza gaussiana scalare (media, varianza) sulla posizione
dello stimolo, e ad ogni passo:

1. **percepisce** (`ActiveInferenceAgent.perceive`): aggiorna la credenza con
   un passo di inferenza bayesiana pesato dalla precisione — la soluzione in
   *forma chiusa* della minimizzazione della free energy variazionale per un
   modello generativo lineare-gaussiano (Bogacz, 2017, "A tutorial on the
   free-energy framework", mostra esplicitamente questa equivalenza fra
   filtro di Kalman e predictive coding). È il contrappunto naturale alla
   Fase 3: lì la stessa minimizzazione richiedeva una discesa del gradiente
   perché il modello generativo era una rete neurale non lineare; qui, con un
   modello generativo semplice, ha una soluzione analitica diretta — due facce
   della stessa medaglia;
2. **agisce** (`ActiveInferenceAgent.select_action`): per ciascuna azione
   candidata calcola la *free energy attesa* — qui scomposta in un termine
   epistemico (quanta incertezza ci si aspetta di eliminare campionando in
   quel punto: `expected_free_energy`) e un termine pragmatico (un mite costo
   di spostamento, l'analogo minimale del costo metabolico di una saccade in
   neuroscienze del movimento oculare) — e sceglie l'azione che la minimizza.
   È una versione semplificata della scomposizione standard
   rischio/ambiguità o epistemico/pragmatico della letteratura (Friston et
   al., "Active inference: a process theory"; Da Costa et al., 2020): qui
   l'unico "obiettivo" dell'agente è vedere chiaramente lo stimolo, quindi il
   termine epistemico fa già il lavoro che normalmente farebbe anche una
   preferenza esplicita sugli esiti — il costo di spostamento resta l'unico
   contrappeso, ed è sufficiente a generare una dinamica non banale
   (esplorare vale la pena solo se il guadagno informativo atteso supera il
   costo del movimento).

Da notare una scelta di design deliberata e realistica: l'agente non conosce
la posizione vera dello stimolo, quindi non può conoscere la precisione vera
della propria osservazione. Usa perciò la propria *credenza* come stima della
distanza (sia per interpretare ciò che osserva, sia per anticipare ciò che
osserverebbe scegliendo un'azione) — esattamente la distinzione fra processo
generativo reale e modello generativo approssimato al cuore del free energy
principle.

## Comportamento atteso

Un comportamento di inseguimento che *emerge* dalla sola minimizzazione della
free energy attesa, senza che all'agente sia mai stato detto "segui lo
stimolo": è proprio così che l'active inference reinterpreta l'attenzione e
il pursuit visivo (Friston, "Active inference and learning"). Il confronto col
DCM e con la rete PC, qui, non è più sulle connessioni apprese, ma sul
*paradigma*: l'attenzione non come modulazione passiva di una connessione
fissa (DCM: matrice B; PC: rappresentazioni collassate), ma come processo
attivo, guidato dal valore atteso dell'informazione.
"""

import numpy as np
import pandas as pd

import config
from src import utils

RESULTS_DIR = config.PROCESSED_DATA_DIR / "active_inference"

N_STEPS = 200
SEED = 0

# Spostamenti possibili della posizione di campionamento ad ogni passo.
ACTIONS = (-1.0, 0.0, 1.0)

# Random walk dello stato nascosto (posizione dello stimolo): deviazione
# standard del rumore di processo aggiunto ad ogni passo. È anche la
# diffusione che il modello generativo dell'agente assume nel proprio passo
# predittivo (un agente con un modello corretto della dinamica del mondo).
PROCESS_STD = 0.5

# Precisione dell'osservazione in funzione della distanza |stimolo - sguardo|:
# decade da PRECISION_MAX (sguardo esattamente sullo stimolo) a PRECISION_MIN
# (sguardo lontano — non si scende mai a zero: anche "guardando altrove"
# arriva sempre un'informazione residua, per quanto sfocata), con scala di
# decadimento PRECISION_LENGTHSCALE.
PRECISION_MIN = 0.1
PRECISION_MAX = 4.0
PRECISION_LENGTHSCALE = 2.0

# Costo pragmatico di uno spostamento, per unità di spostamento al quadrato
# (il "saccade cost" minimale: una mite preferenza a non muoversi più del
# necessario, che rende la scelta dell'azione una scelta vera e propria).
ACTION_COST = 0.05


def _observation_precision(distance):
    """Precisione attesa di un'osservazione, in funzione della distanza fra sguardo e stimolo."""
    falloff = np.exp(-0.5 * (distance / PRECISION_LENGTHSCALE) ** 2)
    return PRECISION_MIN + (PRECISION_MAX - PRECISION_MIN) * falloff


class ActiveInferenceAgent:
    """Agente con credenza gaussiana scalare: percepisce e seleziona azioni minimizzando la free energy (attesa).

    Parameters
    ----------
    prior_mean, prior_var : float
        Credenza iniziale sulla posizione dello stimolo.
    process_std : float
        Deviazione standard della diffusione assunta nel passo predittivo —
        il modello generativo dell'agente per la dinamica del mondo.
    action_cost : float
        Coefficiente del costo pragmatico di spostamento (vedi `expected_free_energy`).
    """

    def __init__(self, prior_mean=0.0, prior_var=4.0, process_std=PROCESS_STD, action_cost=ACTION_COST):
        self.mean = prior_mean
        self.var = prior_var
        self.process_var = process_std ** 2
        self.action_cost = action_cost

    def predict(self):
        """Passo predittivo: la credenza non cambia in media, ma la sua incertezza
        cresce per la diffusione assunta del random walk dello stato (un agente
        che sa che il mondo, lasciato a sé, diventa via via meno prevedibile)."""
        return self.mean, self.var + self.process_var

    def perceive(self, observation, location):
        """Aggiorna la credenza integrando una nuova osservazione.

        Combinazione pesata dalla precisione di credenza predetta e
        osservazione — la soluzione in forma chiusa della minimizzazione
        della free energy variazionale per un modello generativo
        lineare-gaussiano (il contrappunto, qui, alla discesa del gradiente
        della rete di Predictive Coding in Fase 3). La precisione
        dell'osservazione non è nota all'agente: la stima dalla propria
        credenza predetta sulla posizione dello stimolo, non dalla posizione
        vera (che non conosce) — il modello generativo *approssimato* con cui
        opera, distinto dal processo generativo reale.
        """
        mean_pred, var_pred = self.predict()
        precision_obs = _observation_precision(abs(mean_pred - location))
        precision_pred = 1.0 / var_pred
        precision_post = precision_pred + precision_obs
        self.mean = (precision_pred * mean_pred + precision_obs * observation) / precision_post
        self.var = 1.0 / precision_post
        return precision_obs

    def expected_free_energy(self, action, location):
        """Free energy attesa di un'azione candidata = -valore epistemico + costo pragmatico.

        Valore epistemico: la riduzione attesa dell'incertezza (entropia di
        una gaussiana, in forma chiusa: nessun rollout Monte Carlo necessario)
        se l'agente campionasse alla nuova posizione, con la precisione che si
        aspetterebbe di ottenervi — più la nuova posizione è vicina a dove
        l'agente *crede* che si trovi lo stimolo, maggiore il guadagno atteso.
        Costo pragmatico: il costo di spostamento (vedi `ACTION_COST`).
        """
        mean_pred, var_pred = self.predict()
        new_location = location + action
        expected_precision = _observation_precision(abs(mean_pred - new_location))

        var_post = 1.0 / (1.0 / var_pred + expected_precision)
        epistemic_value = 0.5 * np.log(var_pred / var_post)
        pragmatic_cost = self.action_cost * action ** 2
        return -epistemic_value + pragmatic_cost, epistemic_value, pragmatic_cost

    def select_action(self, location, actions=ACTIONS):
        """Sceglie l'azione che minimizza la free energy attesa.

        Returns
        -------
        action : float
        components : dict con `expected_free_energy`, `epistemic_value`, `pragmatic_cost`
            relativi all'azione scelta — utili per ispezionare *perché* è
            stata scelta (esplorazione guidata dal valore informativo, non da
            una regola di tracciamento imposta dall'esterno).
        """
        scored = [(a,) + self.expected_free_energy(a, location) for a in actions]
        action, efe, epistemic, pragmatic = min(scored, key=lambda row: row[1])
        return action, {
            "expected_free_energy": efe,
            "epistemic_value": epistemic,
            "pragmatic_cost": pragmatic,
        }


def _step_environment(true_state, rng):
    """Avanza lo stato nascosto (la posizione dello stimolo) di un passo di random walk."""
    return true_state + rng.normal(0.0, PROCESS_STD)


def _observe(true_state, location, rng):
    """Genera un'osservazione rumorosa: la sua precisione vera dipende dalla distanza reale
    fra sguardo e stimolo (il processo generativo reale, distinto dal modello
    approssimato con cui l'agente interpreta ciò che osserva)."""
    precision = _observation_precision(abs(true_state - location))
    noise_std = 1.0 / np.sqrt(precision)
    return true_state + rng.normal(0.0, noise_std), precision


def run_simulation(n_steps=N_STEPS, seed=SEED):
    """Esegue il ciclo chiuso percezione-azione per `n_steps` passi.

    Ad ogni passo: lo stimolo si muove (random walk), l'agente osserva con
    una precisione che dipende da quanto il proprio sguardo è vicino allo
    stimolo, aggiorna la propria credenza (percezione) e sceglie dove
    guardare al passo successivo minimizzando la free energy attesa (azione).

    Returns
    -------
    pandas.DataFrame, una riga per passo, con le colonne: `step`,
    `true_state`, `location`, `observation`, `true_observation_precision`,
    `belief_mean`, `belief_std`, `believed_observation_precision`, `action`,
    `expected_free_energy`, `epistemic_value`, `pragmatic_cost`.
    """
    rng = np.random.default_rng(seed)
    agent = ActiveInferenceAgent()

    true_state = 0.0
    location = 0.0
    rows = []
    for t in range(n_steps):
        true_state = _step_environment(true_state, rng)
        observation, true_precision = _observe(true_state, location, rng)
        believed_precision = agent.perceive(observation, location)
        action, efe_components = agent.select_action(location)

        rows.append(
            {
                "step": t,
                "true_state": true_state,
                "location": location,
                "observation": observation,
                "true_observation_precision": true_precision,
                "belief_mean": agent.mean,
                "belief_std": float(np.sqrt(agent.var)),
                "believed_observation_precision": believed_precision,
                "action": action,
                **efe_components,
            }
        )
        location = location + action

    return pd.DataFrame(rows)


def _run_passive_baseline(n_steps=N_STEPS, seed=SEED):
    """Stessa simulazione, ma con un agente che non sceglie mai di agire (sguardo fermo all'origine).

    È il termine di paragone che isola il contributo della *selezione attiva*
    dell'azione: stesso ambiente, stessa capacità percettiva — l'unica
    differenza è che questo agente non sceglie mai dove guardare. Il confronto
    con `run_simulation` mostra quanto della capacità di tracciamento derivi
    dall'agire (e non semplicemente dal percepire).
    """
    rng = np.random.default_rng(seed)
    agent = ActiveInferenceAgent()

    true_state = 0.0
    location = 0.0
    tracking_errors, belief_errors = [], []
    for _ in range(n_steps):
        true_state = _step_environment(true_state, rng)
        observation, _ = _observe(true_state, location, rng)
        agent.perceive(observation, location)
        tracking_errors.append(abs(location - true_state))
        belief_errors.append(abs(agent.mean - true_state))

    return {
        "mean_tracking_error": float(np.mean(tracking_errors)),
        "mean_belief_error": float(np.mean(belief_errors)),
    }


def _summarize(trajectory):
    """Statistiche aggregate sulla traiettoria simulata, per il riepilogo e il salvataggio."""
    tracking_error = (trajectory["location"] - trajectory["true_state"]).abs()
    belief_error = (trajectory["belief_mean"] - trajectory["true_state"]).abs()
    action_counts = trajectory["action"].value_counts()
    return {
        "n_steps": int(len(trajectory)),
        "mean_tracking_error": float(tracking_error.mean()),
        "mean_belief_error": float(belief_error.mean()),
        "mean_belief_std": float(trajectory["belief_std"].mean()),
        "action_counts": {str(action): int(count) for action, count in action_counts.items()},
        "mean_expected_free_energy": float(trajectory["expected_free_energy"].mean()),
        "mean_epistemic_value": float(trajectory["epistemic_value"].mean()),
        "mean_pragmatic_cost": float(trajectory["pragmatic_cost"].mean()),
    }


def run_active_inference_demo():
    """Esegue la demo, salva traiettoria e riepilogo, stampa un sommario.

    Salva in `data/processed/active_inference/`: `trajectory.csv` (traiettoria
    completa passo-passo) e `summary.json` (parametri e statistiche
    aggregate), da cui il notebook `05_active_inference_demo.ipynb` leggerà
    per la visualizzazione e l'interpretazione finale.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[active_inference] Eseguo {N_STEPS} passi del ciclo chiuso percezione-azione...")
    trajectory = run_simulation()
    stats = _summarize(trajectory)

    print("[active_inference] Eseguo la simulazione di paragone con un agente passivo (sguardo fermo)...")
    passive_baseline = _run_passive_baseline()

    trajectory.to_csv(RESULTS_DIR / "trajectory.csv", index=False)
    utils.save_json(
        {
            "parameters": {
                "n_steps": N_STEPS,
                "seed": SEED,
                "actions": list(ACTIONS),
                "process_std": PROCESS_STD,
                "precision_min": PRECISION_MIN,
                "precision_max": PRECISION_MAX,
                "precision_lengthscale": PRECISION_LENGTHSCALE,
                "action_cost": ACTION_COST,
            },
            "summary": stats,
            "passive_baseline": passive_baseline,
        },
        RESULTS_DIR / "summary.json",
    )

    print(
        f"[active_inference] Errore medio di tracciamento |sguardo - stimolo| = {stats['mean_tracking_error']:.3f}  "
        f"(errore medio della credenza |credenza - stimolo| = {stats['mean_belief_error']:.3f}, "
        f"incertezza media della credenza = {stats['mean_belief_std']:.3f})"
    )
    print(
        f"[active_inference] Agente passivo di paragone (sguardo fermo): "
        f"errore di tracciamento = {passive_baseline['mean_tracking_error']:.3f}, "
        f"errore della credenza = {passive_baseline['mean_belief_error']:.3f} "
        f"-- l'azione attiva riduce l'errore di tracciamento di "
        f"{(1 - stats['mean_tracking_error'] / passive_baseline['mean_tracking_error']) * 100:.0f}%"
    )
    print(f"[active_inference] Frequenza delle azioni scelte: {stats['action_counts']}")
    print(
        f"[active_inference] Free energy attesa media = {stats['mean_expected_free_energy']:.4f} "
        f"(valore epistemico medio = {stats['mean_epistemic_value']:.4f}, "
        f"costo pragmatico medio = {stats['mean_pragmatic_cost']:.4f})"
    )
    print(f"[active_inference] Risultati salvati in {RESULTS_DIR}/ (trajectory.csv, summary.json)")
