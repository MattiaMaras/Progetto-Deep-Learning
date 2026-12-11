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

## Crediti

Il pacchetto `ood/` è derivato dall'implementazione ufficiale di Xiao, Yan, Amit, *Likelihood Regret: An Out-of-Distribution Detection Score For Variational Auto-encoder*, NeurIPS 2020 ([github.com/XavierXiao/Likelihood-Regret](https://github.com/XavierXiao/Likelihood-Regret)), adattata e corretta. Il codice originale è distribuito con la seguente licenza:

```
MIT License

Copyright (c) 2020 Xavier

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
