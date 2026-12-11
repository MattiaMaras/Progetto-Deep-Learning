"""Dispositivo di calcolo, semi e salvataggio dei risultati."""
import json
import random
from pathlib import Path

import numpy as np
import torch

RADICE = Path(__file__).resolve().parents[1]


def scegli_dispositivo(nome: str | None = None) -> torch.device:
    """mps se disponibile, poi cuda, poi cpu; `nome` forza la scelta."""
    if nome:
        return torch.device(nome)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def fissa_seme(seme: int) -> None:
    random.seed(seme)
    np.random.seed(seme)
    torch.manual_seed(seme)  # vale anche per mps e cuda


def salva_json(dati: dict, percorso: Path) -> None:
    percorso = Path(percorso)
    percorso.parent.mkdir(parents=True, exist_ok=True)
    percorso.write_text(json.dumps(dati, indent=2, ensure_ascii=False))
