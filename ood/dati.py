"""Lettura dei dataset IDX, passaggio a 32x32 e split di validazione."""
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from .utilita import RADICE

CARTELLA_DATI = RADICE / "data"
N_VALIDAZIONE = 6000
SEME_SPLIT = 0


def leggi_idx(percorso: Path) -> np.ndarray:
    """Immagini da un file IDX: 16 byte di intestazione, poi un byte per pixel."""
    dati = Path(percorso).read_bytes()
    n, righe, colonne = (int.from_bytes(dati[i:i + 4], "big") for i in (4, 8, 12))
    return np.frombuffer(dati, np.uint8, offset=16).reshape(n, righe, colonne)


def carica_immagini(nome: str, parte: str = "train") -> np.ndarray:
    prefisso = "train" if parte == "train" else "t10k"
    return leggi_idx(CARTELLA_DATI / nome / "raw" / f"{prefisso}-images-idx3-ubyte")


def a_32(immagini: np.ndarray, modo: str = "padding") -> torch.Tensor:
    """(N, 28, 28) uint8 -> (N, 1, 32, 32) uint8.

    Il padding aggiunge 2 pixel neri per lato e lascia intatti gli altri;
    il resize interpola, come il codice originale.
    """
    if modo == "padding":
        x = np.pad(immagini, ((0, 0), (2, 2), (2, 2)))
    else:
        ridimensiona = T.Resize(32)
        x = np.stack([np.asarray(ridimensiona(Image.fromarray(im))) for im in immagini])
    return torch.from_numpy(x).unsqueeze(1)


def dividi_train_val(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split fisso, uguale per tutti i modelli: non dipende dal seme dell'esperimento."""
    perm = torch.from_numpy(np.random.default_rng(SEME_SPLIT).permutation(len(x)))
    return x[perm[N_VALIDAZIONE:]], x[perm[:N_VALIDAZIONE]]


def fashionmnist(modo: str = "padding") -> dict[str, torch.Tensor]:
    train, val = dividi_train_val(a_32(carica_immagini("FashionMNIST", "train"), modo))
    return {"train": train, "val": val, "test": a_32(carica_immagini("FashionMNIST", "test"), modo)}
