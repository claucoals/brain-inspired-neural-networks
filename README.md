# Brain-Inspired Neural Networks: DCM vs Predictive Coding

Progetto personale di apprendimento che esplora il collegamento tra due
modelli "brain-inspired" che condividono le stesse radici teoriche
(il *free energy principle* di Friston):

- **Dynamic Causal Modelling (DCM)**: modello bayesiano guidato da ipotesi,
  che stima esplicitamente la connettività causale (effettiva) tra regioni
  cerebrali a partire da segnali fMRI.
- **Predictive Coding**: rete neurale gerarchica che impara "da zero" a
  predire i propri input, propagando predizioni top-down ed errori di
  predizione bottom-up.

## Domanda di ricerca

> Una rete di predictive coding allenata sugli stessi segnali fMRI "scopre"
> da sola una struttura causale/gerarchica simile a quella che il DCM
> inferisce a partire da ipotesi sperimentali esplicite?

## Dataset

[SPM "Attention to Visual Motion" fMRI dataset](https://www.fil.ion.ucl.ac.uk/spm/data/attention/)
— il dataset didattico di riferimento per il DCM per fMRI. Definisce tre
regioni di interesse (ROI) che formano una gerarchia visiva:

```
V1 (corteccia visiva primaria) -> V5 (area sensibile al movimento) -> SPC (corteccia parietale superiore, attenzione)
```

L'esperimento manipola l'attenzione del soggetto durante la visione di
stimoli in movimento, e il DCM classico mostra come questa manipolazione
moduli le connessioni dirette tra le regioni (es. V1->V5).

## Struttura del progetto

```
main.py            # CLI che orchestra le fasi: data | dcm | pc | compare | active_inference | all
config.py          # path e costanti condivise
src/               # moduli .py con la logica di ciascuna fase
notebooks/         # notebook dedicati a visualizzazione e analisi
tests/             # sanity check sui modelli generativi
data/              # dataset grezzo e serie temporali estratte
```

## Fasi del progetto

1. **Dati**: scaricamento del dataset ed estrazione delle serie temporali BOLD per V1, V5, SPC
2. **DCM semplificato**: implementazione del modello generativo (equazioni neurali + modello emodinamico di Balloon) e stima della connettività, validata prima su dati simulati
3. **Predictive coding gerarchica**: rete a 3 livelli allenata sulle stesse serie temporali
4. **Confronto**: analisi di quanto la struttura appresa dalla rete PC rispecchi la connettività stimata dal DCM
5. **Active inference**: demo autocontenuta in un mondo simulato — un agente
   minimale chiude il ciclo percezione-azione, tracciando uno stimolo in
   movimento scegliendo dove dirigere lo sguardo per minimizzare la *free
   energy attesa* (completa l'arco "percezione" della Fase 3 con la metà
   mancante, la **selezione dell'azione**)

## Risultati e conclusioni

*(valori dell'ultima esecuzione completa di `python main.py --step all`; per i
dettagli e i grafici interattivi vedere i notebook in `notebooks/`)*

**Il DCM recupera una connettività interpretabile.** Validato su dati
simulati con connettività nota (errore di recupero dei parametri piccolo),
poi stimato sui dati BOLD reali: connessioni intrinseche con segno e ampiezza
plausibili (es. `V5→V1 ≈ 2.34`, `SPC→V5 ≈ -1.05`) e una modulazione
attenzionale di `V1→V5 ≈ 0.20`, coerente con la letteratura DCM su questo
stesso dataset (notebook 02).

**La rete di Predictive Coding, allenata da zero sul solo segnale di V1,
collassa in rappresentazioni ridondanti** invece di scoprire una vera
gerarchia: anche con un *prior* strutturale esplicito (gerarchia di scale
temporali `LEAK_V5 > LEAK_SPC`), gli stati latenti `h_V5` e `h_SPC` finiscono
per essere quasi indistinguibili fra loro (corr ≈ 1.0) e quasi interamente
spiegati da una trasformazione lineare del solo V1 (R² ≈ 0.99) — un fenomeno
di "representation collapse" noto anche nell'apprendimento auto-supervisionato
(notebook 03):

![Diagnostica del collasso rappresentazionale](assets/collapse_diagnostic.png)

**Il confronto diretto fra le due strutture non mostra corrispondenza**
(1 segno concordante su 4 — con sole 4 coppie accostate, il segno è l'unico
indizio descrittivo onesto a questa scala; una correlazione su n=4 sarebbe
troppo rumorosa per essere informativa, e non viene infatti riportata):

![Confronto strutturale: DCM vs Predictive Coding](assets/structural_comparison.png)

**Perché questo non è un fallimento, ma il punto del progetto.** Un confronto
strutturale ha senso solo se *entrambe* le strutture rappresentano qualcosa di
reale — e qui solo il DCM lo fa, perché riceve un'ipotesi di connettività *e*
il disegno sperimentale completo, mentre la rete PC riceve solo un'unica serie
temporale rumorosa e un obiettivo generico (minimizzare l'errore di
predizione). Il confronto rivela quindi, in concreto, **quanta conoscenza a
priori serve** perché un sistema che apprende da zero scopra una gerarchia che
somigli a quella del cervello — un'illustrazione diretta del ruolo dei *prior*
nel *free energy principle* che lega entrambi i paradigmi (interpretazione
completa nel notebook 04).

**Queste conclusioni non dipendono da una scelta fortunata di iperparametri.**
`prior_precision` (DCM) e `LEAK_V5`/`LEAK_SPC` (Predictive Coding) sono fissati
per design o empiricamente, e dichiarati come tali — un controllo di robustezza
dedicato (`src/robustness.py`, `python main.py --step robustness`) ripete
inversione DCM e training PC su un piccolo ventaglio di valori alternativi: il
recupero dei parametri del DCM resta accurato su due ordini di grandezza di
`prior_precision`, e il collasso rappresentazionale della rete PC persiste
(corr(h_V5, h_SPC) > 0.99 in ogni configurazione) per ogni separazione di scale
temporali provata, purché coerente con il *prior* strutturale del progetto
(V5 più "veloce" di SPC). La conclusione è quindi quella della struttura del
problema, non quella di una particolare configurazione numerica (notebook 04).

## Come eseguire

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python main.py --step data       # estrae le serie temporali ROI
python main.py --step dcm        # adatta il modello DCM (su dati simulati e reali)
python main.py --step pc         # allena la rete di predictive coding
python main.py --step compare    # confronta i risultati dei due modelli
python main.py --step robustness # ripete DCM/PC su un ventaglio di iperparametri (controllo di robustezza)
python main.py --step active_inference  # demo di active inference (mondo simulato, non richiede dati fMRI)
python main.py --step all        # esegue tutte le fasi in sequenza
```

I notebook in `notebooks/` caricano gli output salvati da ciascuna fase per
visualizzazione e interpretazione.

### Kernel Jupyter per i notebook

Per eseguire i notebook con tutte le librerie del progetto (numpy, scipy,
nibabel, nilearn, torch, matplotlib, pandas, ...), registra un kernel legato
al virtualenv `.venv` ed selezionalo nell'editor dei notebook (VS Code,
JupyterLab, ecc.):

```bash
source .venv/bin/activate
python -m ipykernel install --user --name=brain-inspired-nn --display-name="Brain-Inspired NN (.venv)"
```

Poi seleziona il kernel **"Brain-Inspired NN (.venv)"** dal menu del notebook.
