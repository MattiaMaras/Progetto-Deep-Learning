"""Stima di log p(x) con importance sampling e score di anomalia (score alto = OOD)."""
import io
import math

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from .likelihood import log_categorica

LOG_2PI = math.log(2 * math.pi)


def kl_normale(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL(N(mu, sigma^2) || N(0, I)) in forma chiusa, per immagine."""
    return -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(-1)


def log_normale(z: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return -0.5 * ((z - mu).pow(2) / logvar.exp() + logvar + LOG_2PI).sum(-1)


@torch.no_grad()
def stima_log_likelihood(encoder, decoder, x_interi: torch.Tensor, k: int = 100,
                         max_elementi: int = 512) -> torch.Tensor:
    """log p(x) ~ logsumexp_k [log p(x|z_k) + log p(z_k) - log q(z_k|x)] - log k, in nat.

    L'encoder si valuta una volta per immagine; il decoder su blocchi di
    al massimo `max_elementi` coppie (campione, immagine).
    """
    b = x_interi.size(0)
    mu, logvar = encoder(x_interi.float() / 255)                 # (B, nz)
    eps = torch.randn(k, *mu.shape, device=mu.device)            # (k, B, nz)
    z = mu + (0.5 * logvar).exp() * eps
    log_pesi = log_normale(z, torch.zeros_like(mu), torch.zeros_like(logvar)) - log_normale(z, mu, logvar)

    passo = max(1, max_elementi // b)
    for i in range(0, k, passo):
        zi = z[i:i + passo]                                      # (p, B, nz)
        p = zi.size(0)
        xi = x_interi.expand(p, *x_interi.shape).reshape(p * b, *x_interi.shape[1:])
        log_pesi[i:i + p] += log_categorica(decoder(zi.reshape(p * b, -1)), xi).view(p, b)
    return torch.logsumexp(log_pesi, 0) - math.log(k)


def log_likelihood_dataset(encoder, decoder, x_interi: torch.Tensor, dispositivo: torch.device,
                           k: int = 100, batch: int = 64) -> np.ndarray:
    encoder.eval()
    decoder.eval()
    risultati = []
    for i in tqdm(range(0, len(x_interi), batch), desc="log p(x)", leave=False):
        xb = x_interi[i:i + batch].to(dispositivo)
        risultati.append(stima_log_likelihood(encoder, decoder, xb, k).cpu())
    return torch.cat(risultati).numpy()


def lunghezza_png(immagine: np.ndarray) -> int:
    """Bit dell'immagine a 8 bit compressa in PNG (Pillow, livello 9)."""
    buffer = io.BytesIO()
    Image.fromarray(immagine).save(buffer, format="PNG", compress_level=9)
    return 8 * buffer.getbuffer().nbytes


def lunghezze_png(x_interi: torch.Tensor) -> np.ndarray:
    return np.array([lunghezza_png(im) for im in x_interi[:, 0].numpy()])


def score_complessita(log_p: np.ndarray, bit_png: np.ndarray) -> np.ndarray:
    """Serrà et al.: -log2 p(x) - L(x), entrambi in bit."""
    return -log_p / math.log(2) - bit_png


def score_complessita_originale(log_p: np.ndarray, bit_png: np.ndarray) -> np.ndarray:
    """Come nel codice di Xiao et al.: nat meno bit."""
    return -log_p - bit_png


def score_rapporto(log_p: np.ndarray, log_p_background: np.ndarray) -> np.ndarray:
    """Ren et al.: -LLR(x) = -[log p(x) - log p_background(x)]."""
    return -(log_p - log_p_background)
