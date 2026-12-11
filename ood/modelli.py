"""VAE convoluzionale in stile DCGAN, derivato dal codice di Xiao et al. (2020)."""
import torch
from torch import nn

NZ = 100
NGF = 32


def blocco_conv(c_in: int, c_out: int) -> list[nn.Module]:
    # niente bias: lo fornisce la BatchNorm che segue
    return [nn.Conv2d(c_in, c_out, 4, 2, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(True)]


def blocco_convt(c_in: int, c_out: int, passo: int, padding: int) -> list[nn.Module]:
    return [nn.ConvTranspose2d(c_in, c_out, 4, passo, padding, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(True)]


class Encoder(nn.Module):
    def __init__(self, nc: int = 1, ngf: int = NGF, nz: int = NZ):
        super().__init__()
        self.main = nn.Sequential(
            *blocco_conv(nc, ngf),           # (B, 1, 32, 32) -> (B, 32, 16, 16)
            *blocco_conv(ngf, 2 * ngf),      # -> (B, 64, 8, 8)
            *blocco_conv(2 * ngf, 4 * ngf),  # -> (B, 128, 4, 4)
        )
        self.mu = nn.Conv2d(4 * ngf, nz, 4)      # -> (B, 100, 1, 1)
        self.logvar = nn.Conv2d(4 * ngf, nz, 4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.main(x)
        return self.mu(h).flatten(1), self.logvar(h).flatten(1)


class Decoder(nn.Module):
    """Produce k valori per pixel: 256 logit per la likelihood categorica."""

    def __init__(self, k: int = 256, nc: int = 1, ngf: int = NGF, nz: int = NZ):
        super().__init__()
        self.k, self.nc = k, nc
        self.main = nn.Sequential(
            *blocco_convt(nz, 4 * ngf, 1, 0),       # (B, 100, 1, 1) -> (B, 128, 4, 4)
            *blocco_convt(4 * ngf, 2 * ngf, 2, 1),  # -> (B, 64, 8, 8)
            *blocco_convt(2 * ngf, ngf, 2, 1),      # -> (B, 32, 16, 16)
            nn.ConvTranspose2d(ngf, nc * k, 4, 2, 1, bias=False),  # -> (B, nc*k, 32, 32)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out = self.main(z.view(z.size(0), -1, 1, 1))
        b, _, h, w = out.shape
        return out.view(b, self.nc, self.k, h, w).permute(0, 1, 3, 4, 2)  # (B, nc, 32, 32, k)


def inizializza_pesi(m: nn.Module) -> None:
    """Inizializzazione del DCGAN, come nel codice originale."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


def riparametrizza(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return mu + (0.5 * logvar).exp() * torch.randn_like(mu)
