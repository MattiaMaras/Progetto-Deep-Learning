# Chi sa di non sapere? Rilevamento di input fuori distribuzione con i Variational Autoencoder

Progetto d'esame del corso di Machine e Deep Learning (Università della Calabria, DIMES, a.a. 2026/27).

La domanda: la likelihood stimata da un VAE è uno score affidabile per riconoscere input fuori distribuzione (OOD)? Quando fallisce, perché fallisce, e come si corregge? Il punto di partenza è Nalisnick et al., *Do Deep Generative Models Know What They Don't Know?* (ICLR 2019): un modello addestrato su FashionMNIST assegna likelihood più alta a MNIST.

## Struttura

```
ood/            pacchetto: dati, modelli, likelihood, score, addestramento, metriche
esperimenti/    uno script per esperimento (E1-E4)
analisi/        figure e tabelle generate da risultati/
risultati/      json e csv prodotti dagli esperimenti
figure/         figure finali
```

## Ambiente

Python 3.13. Su Mac con Apple Silicon il codice usa il backend MPS di PyTorch, altrimenti CUDA o CPU.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

I dataset FashionMNIST e MNIST vanno messi in formato IDX in `data/FashionMNIST/raw/` e `data/MNIST/raw/`.
