"""data/dataset.h5 okuyucusu. Veri küçük olduğundan (600 örnek) tümüyle belleğe alınır."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

ARRAYS = ("X", "cond", "log_dose", "rel_error", "mask", "energy_MeV", "spec_gamma", "spec_neutron")


class DoseDataset(Dataset):
    def __init__(self, path: Path, split: str):
        with h5py.File(path) as f:
            if split not in f:
                raise ValueError(f"{path} içinde '{split}' bölümü yok")
            group = f[split]
            self.ids = [i.decode() for i in group["id"][:]]
            data = {name: torch.from_numpy(group[name][:]) for name in ARRAYS}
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
