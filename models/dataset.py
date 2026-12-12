"""data/dataset.h5 okuyucusu. Veri küçük olduğundan (600 örnek) tümüyle belleğe alınır."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

ARRAYS = ("X", "cond", "log_dose", "rel_error", "mask", "energy_MeV", "spec_gamma", "spec_neutron")


class DoseDataset(Dataset):
    """splits birden çok bölüm içerirse art arda eklenir; limit ilk örneklerle sınırlar."""

    def __init__(self, path: Path, *splits: str, limit: int | None = None):
        with h5py.File(path) as f:
            missing = [s for s in splits if s not in f]
            if missing or not splits:
                raise ValueError(f"{path} içinde bölüm yok: {', '.join(missing)}")
            self.ids = [i.decode() for s in splits for i in f[s]["id"][:]][:limit]
            data = {
                name: torch.from_numpy(np.concatenate([f[s][name][:limit] for s in splits]))[:limit]
                for name in ARRAYS
            }
            low, high = f.attrs["channel_low"], f.attrs["channel_high"]
            dz, dy, dx = f.attrs["voxel_mm_zyx"]
            self.shield_end = int(f.attrs["shield_end_slice"])
        # Doz [Gy] -> enerji [MeV] çevrimi için log10 voksel kütlesi [kg]
        log_density = data["X"][:, 1:2] * float(high[1] - low[1]) + float(low[1])
        volume_cm3 = dx * dy * dz / 1000.0
        data["log_mass"] = log_density + float(np.log10(volume_cm3 * 1.0e-3))
        self.data = data

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {name: tensor[index] for name, tensor in self.data.items()}
