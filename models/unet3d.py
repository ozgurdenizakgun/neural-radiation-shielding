"""Doz haritası ve çıkış spektrumu için iki başlıklı 3B Residual U-Net."""
from __future__ import annotations

import torch
from torch import nn

GAMMA_BINS = 128
NEUTRON_BINS = 132


def symmetrize_d4(x: torch.Tensor) -> torch.Tensor:
    """Son iki eksende sekiz D4 dönüşümünün ortalaması."""
    x = (x + x.transpose(-1, -2)) / 2
    x = (x + x.flip(-1)) / 2
    return (x + x.flip(-2)) / 2


class ResidualBlock(nn.Module):
    """İki evrişim + Squeeze-and-Excitation; cond (parçacık, enerji) FiLM ile girer."""

    def __init__(self, c_in: int, c_out: int, c_cond: int, dropout: float):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, c_out)
        self.norm2 = nn.GroupNorm(8, c_out)
        self.conv1 = nn.Conv3d(c_in, c_out, 3, padding=1)
        self.conv2 = nn.Conv3d(c_out, c_out, 3, padding=1)
        self.film = nn.Linear(c_cond, 2 * c_out)
        self.squeeze = nn.Sequential(
            nn.Linear(c_out, c_out // 4), nn.SiLU(), nn.Linear(c_out // 4, c_out), nn.Sigmoid()
        )
        self.skip = nn.Conv3d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.dropout = nn.Dropout3d(dropout)
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm1(self.conv1(x))
        scale, shift = self.film(cond)[:, :, None, None, None].chunk(2, dim=1)
        h = self.dropout(self.activation(h * (1 + scale) + shift))
        h = self.norm2(self.conv2(h))
        h = h * self.squeeze(h.mean(dim=(2, 3, 4)))[:, :, None, None, None]
        return self.activation(h + self.skip(x))


class DoseUNet(nn.Module):
    """X [n,4,72,16,16], cond [n,2] -> log10 doz [n,1,72,16,16] ve iki spektrum.

    Spektrum başlığı sqrt(sayım) tahmin eder: Poisson gürültüsünü binler arasında eşitler.
    Çıktı, eğitimden bağımsız olarak tam D4 simetriktir.
    """

    def __init__(self, base: int = 24, levels: int = 3, dropout: float = 0.1,
                 dose_mean: float = -13.0, dose_std: float = 1.5):  # fmt: skip
        super().__init__()
        self.config = {"base": base, "levels": levels, "dropout": dropout,
                       "dose_mean": dose_mean, "dose_std": dose_std}  # fmt: skip
        self.dose_mean, self.dose_std = dose_mean, dose_std
        c_cond = 32
        self.embed = nn.Sequential(
            nn.Linear(2, c_cond), nn.SiLU(), nn.Linear(c_cond, c_cond), nn.SiLU()
        )
        widths = [base * 2**i for i in range(levels + 1)]
        # 4 fizik kanalı + derinlik konumu
        self.encoder = nn.ModuleList(
            ResidualBlock(a, b, c_cond, dropout) for a, b in zip([5, *widths[:-2]], widths[:-1])
        )
        self.down = nn.ModuleList(nn.Conv3d(w, w, 2, stride=2) for w in widths[:-1])
        self.bottleneck = ResidualBlock(widths[-2], widths[-1], c_cond, dropout)
        self.up = nn.ModuleList(
            nn.ConvTranspose3d(2 * w, w, 2, stride=2) for w in reversed(widths[:-1])
        )
        self.decoder = nn.ModuleList(
            ResidualBlock(2 * w, w, c_cond, dropout) for w in reversed(widths[:-1])
        )
        self.dose_head = nn.Conv3d(base, 1, 1)
        # Derinlik bilgisi korunsun diye yalnızca yanal eksenlerde ortalama alınır.
        bottleneck_depth = 72 // 2**levels
        self.spectrum_head = nn.Sequential(
            nn.Linear(widths[-1] * bottleneck_depth + c_cond, 256), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(256, GAMMA_BINS + NEUTRON_BINS), nn.Softplus(),
        )  # fmt: skip
        # Spektrum binleri sıfıra yakındır. Softplus(0) = 0.69 ile başlamak, ilk adımlarda
        # 260 binin toplam kaybının doz kaybını bastırmasına yol açar.
        nn.init.constant_(self.spectrum_head[-2].bias, -4.0)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> dict[str, torch.Tensor]:
        c = self.embed(cond)
        depth = torch.linspace(0, 1, x.shape[2], device=x.device, dtype=x.dtype)
        depth = depth[None, None, :, None, None].expand(len(x), 1, *x.shape[2:])
        h = torch.cat([x, depth], dim=1)
        skips = []
        for block, down in zip(self.encoder, self.down):
            h = block(h, c)
            skips.append(h)
            h = down(h)
        h = self.bottleneck(h, c)
        spectrum = self.spectrum_head(torch.cat([h.mean(dim=(3, 4)).flatten(1), c], dim=1))
        for up, block, skip in zip(self.up, self.decoder, reversed(skips)):
            h = block(torch.cat([up(h), skip], dim=1), c)
        log_dose = symmetrize_d4(self.dose_head(h)) * self.dose_std + self.dose_mean
        return {
            "log_dose": log_dose,
            "sqrt_gamma": spectrum[:, :GAMMA_BINS],
            "sqrt_neutron": spectrum[:, GAMMA_BINS:],
        }
