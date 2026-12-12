"""Fizik bilgili kayıp: ağırlıklı log-doz + arayüz gradyanı + depolanan enerji + spektrum."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

MEV_PER_GY_KG = 6.241509074e12


@dataclass
class LossWeights:
    gradient: float = 0.5
    energy: float = 0.1
    spectrum: float = 1.0


def voxel_weight(
    rel_error: torch.Tensor, mask: torch.Tensor, noise_scale: float = 0.1
) -> torch.Tensor:
    """Monte Carlo gürültüsü noise_scale'i aşan voksellerin etkisi hızla azalır."""
    return mask / (1.0 + (rel_error / noise_scale) ** 2)


def weighted_mean(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (value * weight).sum() / weight.sum().clamp_min(1.0e-6)


def deposited_energy(
    log_dose: torch.Tensor, log_mass: torch.Tensor, mask: torch.Tensor, shield_end: int
) -> torch.Tensor:
    """Birincil başına [zırh, fantom] içinde depolanan enerji [MeV], [n,2]."""
    energy = MEV_PER_GY_KG * torch.exp((log_dose + log_mass) * 2.302585093) * mask
    return torch.stack(
        [part.sum(dim=(1, 2, 3, 4)) for part in (energy[:, :, :shield_end], energy[:, :, shield_end:])],
        dim=1,
    )


def total_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    shield_end: int,
    weights: LossWeights,
) -> dict[str, torch.Tensor]:
    weight = voxel_weight(batch["rel_error"], batch["mask"])
    error = output["log_dose"] - batch["log_dose"]
    dose = weighted_mean(F.huber_loss(error, torch.zeros_like(error), reduction="none", delta=0.3), weight)

    # Komşu voksel farklarının hatası = hatanın farkı. Çift ağırlığı, gürültülü olana göredir.
    gradient = error.new_zeros(())
    for axis in (2, 3, 4):
        n = error.shape[axis]
        a, b = error.narrow(axis, 0, n - 1), error.narrow(axis, 1, n - 1)
        pair = torch.minimum(weight.narrow(axis, 0, n - 1), weight.narrow(axis, 1, n - 1))
        gradient = gradient + weighted_mean((b - a).abs(), pair) / 3

    # Hedef kaynak enerjisi değil, Geant4'ün depolanan enerjisidir: nötron yakalaması enerji ekler.
    predicted = deposited_energy(output["log_dose"], batch["log_mass"], batch["mask"], shield_end)
    energy = (torch.log(predicted) - torch.log(batch["energy_MeV"][:, 1:])).abs().mean()

    spectrum = sum(
        ((output[f"sqrt_{p}"] - batch[f"spec_{p}"].sqrt()) ** 2).sum(dim=1).mean()
        for p in ("gamma", "neutron")
    )
    total = (
        dose + weights.gradient * gradient + weights.energy * energy + weights.spectrum * spectrum
    )
    return {"total": total, "dose": dose, "gradient": gradient, "energy": energy,
            "spectrum": spectrum}  # fmt: skip
