"""Rete gerarchica di predictive coding a 3 livelli, allineata alla gerarchia V1 -> V5 -> SPC.

Ispirata alla formulazione classica della predictive coding (Rao & Ballard,
1999; Friston, 2005, "A theory of cortical responses"): ogni livello genera
una predizione "top-down" dell'attività del livello sottostante; lo scarto fra
predizione e osservazione (l'errore di predizione) si propaga "bottom-up" e
aggiorna lo stato del livello superiore. Allenare la rete a minimizzare la
somma di questi errori è — nella lettura di Friston — una forma elementare di
minimizzazione della "free energy" variazionale.

Una scelta di design deliberata, che la rende un confronto interessante con il
DCM (vedi `src/comparison.py`, Fase 4): la rete osserva **solo** il segnale di
V1 (l'ingresso "sensoriale" della gerarchia visiva, come l'input "Photic" che
nel DCM guida unicamente V1). Gli stati di V5 e SPC sono variabili latenti
*inferite* dalla rete stessa, mai osservate durante il training — a differenza
del DCM, a cui forniamo sia i segnali osservati di tutte e tre le ROI sia il
disegno sperimentale noto (Photic/Motion/Attention). Il confronto più
interessante della Fase 4 sarà quindi chiedersi: le rappresentazioni che la
rete "scopre" da sola per V5 e SPC somigliano ai segnali BOLD osservati in
quelle stesse regioni?

Una seconda scelta di design, necessaria in pratica: senza alcun vincolo
strutturale, minimizzare semplicemente la somma degli errori di predizione
porta la rete a una soluzione degenere — copiare l'input a ogni livello (così
ogni "predizione" può annullare il proprio errore banalmente, e la gerarchia
collassa in rappresentazioni pressoché identiche). È un fallimento noto degli
obiettivi di predictive coding "ingenui". Il rimedio standard, fondato in
neuroscienza, è una **gerarchia di scale temporali**: le aree corticali di
ordine superiore integrano l'informazione su finestre più lunghe e mutano più
lentamente (Kiebel, Daunizeau & Friston, 2008, "A hierarchy of time-scales and
the brain"; Murray et al., 2014). Diamo quindi a ciascun livello latente una
propria costante di tempo fissa (`LEAK_V5 > LEAK_SPC`, V5 più "veloce" di SPC)
— un *prior* strutturale che vincola cosa la rete può scoprire, nello stesso
spirito delle scelte di design del nostro DCM (parametri emodinamici fissi,
ipotesi di connettività sparsa dichiarata esplicitamente).

Per rendere i pesi appresi direttamente confrontabili con le voci scalari
delle matrici A/B/C del DCM, ogni livello mantiene uno stato **scalare** (non
un vettore), e ogni connessione fra livelli è un singolo peso scalare:

- `D1`, `D2` — pesi generativi "top-down" (V5 -> predizione di V1, SPC ->
  predizione di V5): l'analogo, nella rete, delle connessioni "backward" del
  DCM (SPC -> V5, V5 -> V1);
- `E1`, `E2` — pesi di aggiornamento guidato dall'errore "bottom-up" (errore
  su V1 -> aggiorna V5, errore su V5 -> aggiorna SPC): l'analogo delle
  connessioni "forward" del DCM (V1 -> V5, V5 -> SPC);
- `R1`, `R2` — dinamiche ricorrenti intrinseche di ciascun livello latente:
  l'analogo, nella rete, delle autoconnessioni della matrice A (che nel nostro
  DCM sono fisse, mentre qui sono apprese).

Sei pesi liberi in totale — lo stesso numero di parametri liberi della nostra
ipotesi di connettività DCM (4 in A, 1 in B, 1 in C): un confronto diretto e
simmetrico fra le due strutture nella Fase 4.
"""

import torch
import torch.nn as nn

LEVEL_NAMES = ["V1", "V5", "SPC"]

# Costanti di tempo di default dei due livelli latenti (gerarchia delle scale
# temporali corticali): quanto ciascuno stato si aggiorna verso il proprio
# nuovo valore "candidato" ad ogni passo. V5 (più vicino alla periferia
# sensoriale) integra rapidamente; SPC (più alto in gerarchia) integra
# lentamente, fungendo da "memoria" più stabile — una pressione strutturale
# che impedisce ai due livelli di collassare in copie l'uno dell'altro.
# `PredictiveCodingNetwork` le accetta anche come parametri del costruttore
# (vedi `src/robustness.py`): qui restano i valori di default usati in tutto
# il resto del progetto, non un'opzione di configurazione generica.
LEAK_V5 = 0.50
LEAK_SPC = 0.10


class PredictiveCodingNetwork(nn.Module):
    """Rete con predizioni top-down ed errori di predizione bottom-up tra livelli.

    Ad ogni passo temporale t, per ciascun livello latente i (V5, poi SPC, in
    quest'ordine — l'aggiornamento "risale" la gerarchia entro lo stesso
    istante):

    1. genera una predizione top-down dell'attività del livello sottostante,
       a partire dalla propria credenza *precedente* `h[t-1]`;
    2. calcola l'errore di predizione fra questa e l'attività osservata (per
       V1) o inferita (per V5, confrontata con la predizione di SPC);
    3. combina l'errore "bottom-up" con la propria dinamica ricorrente in una
       credenza "candidata", poi aggiorna la propria credenza integrando
       quella candidata con un tasso fisso (`LEAK_V5`/`LEAK_SPC`) — la
       gerarchia di scale temporali che separa i due livelli.

    La somma degli errori di predizione ai due livelli è la perdita da
    minimizzare in `pc_training.train_pc_network`.
    """

    def __init__(self, seed=0, leak_v5=LEAK_V5, leak_spc=LEAK_SPC):
        super().__init__()
        self.leak_v5 = leak_v5
        self.leak_spc = leak_spc
        generator = torch.Generator().manual_seed(seed)

        def _init():
            return nn.Parameter(torch.randn((), generator=generator) * 0.1)

        self.D1 = _init()  # V5 -> predizione top-down di V1
        self.D2 = _init()  # SPC -> predizione top-down di V5
        self.E1 = _init()  # errore su V1 -> aggiornamento bottom-up di V5
        self.E2 = _init()  # errore su V5 -> aggiornamento bottom-up di SPC
        self.R1 = _init()  # dinamica ricorrente intrinseca di V5
        self.R2 = _init()  # dinamica ricorrente intrinseca di SPC

    def forward(self, x_v1):
        """Elabora la sequenza osservata di V1, inferendo V5 e SPC passo per passo.

        Parameters
        ----------
        x_v1 : Tensor, shape (n_timepoints,)
            Segnale BOLD osservato di V1 (variazione frazionaria attorno alla
            media) — l'unico ingresso "clampato" ai dati.

        Returns
        -------
        dict di Tensor, ciascuno di forma (n_timepoints,):
            `h_v5`, `h_spc`     — stati latenti inferiti (le "rappresentazioni
                                  scoperte" di V5 e SPC);
            `pred_v1`, `pred_v5` — predizioni top-down generate ad ogni istante;
            `err_v1`, `err_v5`   — errori di predizione bottom-up.
        """
        n_timepoints = x_v1.shape[0]

        h_v5 = torch.zeros(())
        h_spc = torch.zeros(())

        h_v5_seq, h_spc_seq = [], []
        pred_v1_seq, pred_v5_seq = [], []
        err_v1_seq, err_v5_seq = [], []

        for t in range(n_timepoints):
            pred_v1 = self.D1 * torch.tanh(h_v5)
            err_v1 = x_v1[t] - pred_v1
            candidate_v5 = torch.tanh(self.E1 * err_v1 + self.R1 * h_v5)
            h_v5 = (1.0 - self.leak_v5) * h_v5 + self.leak_v5 * candidate_v5

            pred_v5 = self.D2 * torch.tanh(h_spc)
            err_v5 = h_v5 - pred_v5
            candidate_spc = torch.tanh(self.E2 * err_v5 + self.R2 * h_spc)
            h_spc = (1.0 - self.leak_spc) * h_spc + self.leak_spc * candidate_spc

            h_v5_seq.append(h_v5)
            h_spc_seq.append(h_spc)
            pred_v1_seq.append(pred_v1)
            pred_v5_seq.append(pred_v5)
            err_v1_seq.append(err_v1)
            err_v5_seq.append(err_v5)

        return {
            "h_v5": torch.stack(h_v5_seq),
            "h_spc": torch.stack(h_spc_seq),
            "pred_v1": torch.stack(pred_v1_seq),
            "pred_v5": torch.stack(pred_v5_seq),
            "err_v1": torch.stack(err_v1_seq),
            "err_v5": torch.stack(err_v5_seq),
        }

    def free_energy(self, outputs):
        """Somma degli errori di predizione quadratici ai due livelli (proxy della "free energy")."""
        return (outputs["err_v1"] ** 2).mean() + (outputs["err_v5"] ** 2).mean()

    def weights_dict(self):
        """Restituisce i sei pesi scalari appresi come float, per il salvataggio/confronto."""
        return {
            name: float(getattr(self, name).detach())
            for name in ("D1", "D2", "E1", "E2", "R1", "R2")
        }
