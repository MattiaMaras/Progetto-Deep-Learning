"""Addestramento del VAE, anche su dati perturbati (modello di background di Ren et al.)."""
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .likelihood import log_categorica
from .modelli import riparametrizza
from .score import kl_normale


def perturba(x_interi: torch.Tensor, mu: float) -> torch.Tensor:
    """Ogni pixel, con probabilità mu, diventa un valore casuale in 0..255."""
    maschera = torch.rand(x_interi.shape, device=x_interi.device) < mu
    rumore = torch.randint(0, 256, x_interi.shape, device=x_interi.device, dtype=x_interi.dtype)
    return torch.where(maschera, rumore, x_interi)


def loss_vae(encoder, decoder, x_interi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Ricostruzione e KL medie per immagine: la loss è -ELBO."""
    mu, logvar = encoder(x_interi.float() / 255)
    ricostruzione = -log_categorica(decoder(riparametrizza(mu, logvar)), x_interi)
    return ricostruzione.mean(), kl_normale(mu, logvar).mean()


@torch.no_grad()
def valuta_vae(encoder, decoder, x_interi: torch.Tensor, batch: int, dispositivo: torch.device) -> float:
    encoder.eval()
    decoder.eval()
    totale = 0.0
    for i in range(0, len(x_interi), batch):
        xb = x_interi[i:i + batch].to(dispositivo)
        ricostruzione, kl = loss_vae(encoder, decoder, xb)
        totale += (ricostruzione + kl).item() * len(xb)
    return totale / len(x_interi)


def addestra_vae(encoder, decoder, train: torch.Tensor, val: torch.Tensor, percorso: Path,
                 dispositivo: torch.device, epoche: int, lr: float = 5e-4, batch: int = 64,
                 weight_decay: float = 3e-5, mu_perturbazione: float = 0.0) -> list[dict]:
    """Salva in `percorso` i pesi con la migliore loss di validazione."""
    if mu_perturbazione > 0:
        # il modello di background si sceglie sui dati che deve modellare: validazione perturbata
        val = perturba(val, mu_perturbazione)
    parametri = list(encoder.parameters()) + list(decoder.parameters())
    ottimizzatore = torch.optim.Adam(parametri, lr=lr, weight_decay=weight_decay)
    loader = DataLoader(TensorDataset(train), batch_size=batch, shuffle=True)
    percorso = Path(percorso)
    percorso.parent.mkdir(parents=True, exist_ok=True)

    storia, migliore = [], math.inf
    for epoca in range(1, epoche + 1):
        encoder.train()
        decoder.train()
        somma_ric = somma_kl = 0.0  # tensori: .item() a ogni passo rallenterebbe la GPU
        for (xb,) in tqdm(loader, desc=f"epoca {epoca}/{epoche}", leave=False):
            xb = xb.to(dispositivo)
            if mu_perturbazione > 0:
                xb = perturba(xb, mu_perturbazione)
            ricostruzione, kl = loss_vae(encoder, decoder, xb)
            ottimizzatore.zero_grad()
            (ricostruzione + kl).backward()
            ottimizzatore.step()
            somma_ric += ricostruzione.detach() * len(xb)
            somma_kl += kl.detach() * len(xb)

        loss_val = valuta_vae(encoder, decoder, val, batch, dispositivo)
        ricostruzione, kl = somma_ric.item() / len(train), somma_kl.item() / len(train)
        storia.append({"epoca": epoca, "ricostruzione": ricostruzione, "kl": kl, "loss_val": loss_val})
        print(f"epoca {epoca}: train {ricostruzione + kl:.1f}  val {loss_val:.1f}")
        if loss_val < migliore:
            migliore = loss_val
            torch.save({"encoder": encoder.state_dict(), "decoder": decoder.state_dict(), "epoca": epoca}, percorso)
    return storia
