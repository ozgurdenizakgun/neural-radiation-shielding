"""Eğitilmiş model(ler)le tahmin ve voksel bazlı epistemik belirsizlik.

Birden çok checkpoint verilirse Deep Ensemble, samples > 0 ise Monte Carlo Dropout uygulanır;
ikisi birleştirilebilir. Belirsizlik, tahminlerin log10 doz uzayındaki standart sapmasıdır.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from unet3d import DoseUNet


@dataclass
class Prediction:
    log_dose: np.ndarray  # [n,D,H,W]
    log_dose_std: np.ndarray  # [n,D,H,W]; tek ve dropout'suz modelde sıfır
    spectrum: dict[str, np.ndarray]  # gamma [n,128], neutron [n,132]


class Surrogate:
    def __init__(self, checkpoints: Sequence[Path], device: torch.device):
        if not checkpoints:
            raise ValueError("en az bir checkpoint gerekli")
        self.device = device
        self.models = []
        sizes = []
        for path in checkpoints:
            state = torch.load(path, map_location=device, weights_only=True)
            model = DoseUNet(**state["config"]).to(device)
            model.load_state_dict(state["model"])
            self.models.append(model.eval())
            sizes.append(len(state.get("train_ids", [])))
        self.n_training = min(sizes)  # en az veriyle eğitilen modelin örnek sayısı

    def passes(self, x: np.ndarray, cond: np.ndarray, samples: int = 0) -> Iterator[dict]:
        """Her model ve her dropout örneği için ağın ham çıktısı, cihaz üzerinde."""
        x_device = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        cond_device = torch.as_tensor(cond, dtype=torch.float32, device=self.device)
        for model in self.models:
            for module in model.modules():
                if isinstance(module, (nn.Dropout, nn.Dropout3d)):
                    module.train(samples > 0)
            for _ in range(max(samples, 1)):
                with torch.inference_mode():
                    out = model(x_device, cond_device)
                yield out

    def predict(self, x: np.ndarray, cond: np.ndarray, samples: int = 0) -> Prediction:
        doses, gammas, neutrons = [], [], []
        for out in self.passes(x, cond, samples):
            doses.append(out["log_dose"][:, 0].cpu().numpy())
            gammas.append(out["sqrt_gamma"].square().cpu().numpy())
            neutrons.append(out["sqrt_neutron"].square().cpu().numpy())
        ddof = 1 if len(doses) > 1 else 0
        return Prediction(
            log_dose=np.mean(doses, axis=0),
            log_dose_std=np.std(doses, axis=0, ddof=ddof),
            spectrum={"gamma": np.mean(gammas, axis=0), "neutron": np.mean(neutrons, axis=0)},
        )
