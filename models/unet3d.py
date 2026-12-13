"""Doz haritası ve çıkış spektrumu için iki başlıklı 3B Residual U-Net."""
from __future__ import annotations

import math

import torch
from torch import nn

GAMMA_BINS = 128
NEUTRON_BINS = 132
# Spektrum binleri logaritmiktir: log10(E / 1 MeV) sınırları
GAMMA_RANGE = (-2.0, math.log10(20.0))
NEUTRON_RANGE = (-10.0, math.log10(20.0))
# data_pipeline/preprocess.py ile aynı olmalı (tests/test_model.py denetler)
FLUENCE_CHANNEL, FLUENCE_LOW, FLUENCE_HIGH = 3, -8.0, -1.5
PHANTOM_START = 32
BEAM_AREA_CM2 = math.pi * 4.0**2


def source_bin(log_energy: torch.Tensor, limits: tuple[float, float], bins: int) -> torch.Tensor:
    """Kaynak enerjisinin düştüğü spektrum bini, [n]."""
    low, high = limits
    return ((log_energy - low) / (high - low) * bins).floor().long().clamp(0, bins - 1)


def uncollided_transmission(x: torch.Tensor) -> torch.Tensor:
    """Fantoma hiç etkileşmeden ulaşan birincil kesri (Beer-Lambert), [n].

    Demetle tam örtülen dört merkez vokselden okunur.
    """
    middle = x.shape[-1] // 2
    centre = slice(middle - 1, middle + 1)
    scaled = x[:, FLUENCE_CHANNEL, PHANTOM_START, centre, centre].mean(dim=(1, 2))
    return 10.0 ** (scaled * (FLUENCE_HIGH - FLUENCE_LOW) + FLUENCE_LOW) * BEAM_AREA_CM2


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
    Kaynak parçacığının spektrumunda bilinen fizik ağa verilir, öğretilmez:
      - saçılmamış tepe kaynak enerjisinin binindedir ve en az Beer-Lambert geçirgenliği kadardır,
      - kaynak enerjisinin üstünde kaynak parçacığı yoktur.
    Geri kalanı iki parçadır: sabit enerjilere bağlı olan (termal tepe, 511 keV) ve kaynak
    enerjisine göre kayan (saçılma sürekliliği).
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
            nn.Dropout(dropout), nn.Linear(256, 2 * (GAMMA_BINS + NEUTRON_BINS)), nn.Softplus(),
        )  # fmt: skip
        # Spektrum binleri sıfıra yakındır. Softplus(0) = 0.69 ile başlamak, ilk adımlarda
        # yüzlerce binin toplam kaybının doz kaybını bastırmasına yol açar.
        nn.init.constant_(self.spectrum_head[-2].bias, -4.0)

    @staticmethod
    def source_spectrum(
        fixed: torch.Tensor, relative: torch.Tensor, log_energy: torch.Tensor,
        limits: tuple[float, float], peak: torch.Tensor,
    ) -> torch.Tensor:  # fmt: skip
        """Kaynakla aynı türden parçacıkların sqrt(sayım) spektrumu; relative[:, 0] kaynak bini."""
        bins = fixed.shape[1]
        below = source_bin(log_energy, limits, bins)[:, None] - torch.arange(
            bins, device=fixed.device
        )
        scattered = fixed + relative.gather(1, below.clamp_min(0))
        return scattered * (below >= 0) + peak[:, None] * (below == 0)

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

        gamma, neutron, gamma_relative, neutron_relative = spectrum.split(
            [GAMMA_BINS, NEUTRON_BINS, GAMMA_BINS, NEUTRON_BINS], dim=1
        )
        is_neutron, log_energy = cond[:, :1] > 0.5, cond[:, 1]
        peak = uncollided_transmission(x).sqrt()
        gamma_source = self.source_spectrum(gamma, gamma_relative, log_energy, GAMMA_RANGE, peak)
        neutron_source = self.source_spectrum(
            neutron, neutron_relative, log_energy, NEUTRON_RANGE, peak
        )
        # Öteki tür ikincildir (ör. yakalama gaması): kaynak enerjisini aşabilir, tepesi yoktur.
        return {
            "log_dose": log_dose,
            "sqrt_gamma": torch.where(is_neutron, gamma, gamma_source),
            "sqrt_neutron": torch.where(is_neutron, neutron_source, neutron),
        }
