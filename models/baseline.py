"""Karşılaştırma için basit model: voksel başına ikinci derece ridge regresyonu.

Her voksel yalnızca kendi girdilerine bakar, komşularını görmez. U-Net bunu belirgin biçimde
geçemiyorsa 3B ağın karmaşıklığına gerek yoktur.
"""
from __future__ import annotations

import numpy as np

RIDGE = 1.0e-3


def features(x: np.ndarray, log_energy: float) -> np.ndarray:
    """x [4,D,H,W] -> [D*H*W, f]: girdiler, enerji, derinlik, yarıçap ve ikili çarpımları."""
    depth, height, width = x.shape[1:]
    z, y, lateral = np.meshgrid(
        np.linspace(0, 1, depth), np.linspace(-1, 1, height), np.linspace(-1, 1, width),
        indexing="ij",
    )  # fmt: skip
    behind_shield = np.maximum(z - 32 / (depth - 1), 0.0)
    base = [*x, np.full(z.shape, log_energy), z, behind_shield, np.hypot(y, lateral)]
    flat = np.stack([b.ravel() for b in base], axis=1).astype(np.float64)
    i, j = np.triu_indices(flat.shape[1])
    return np.concatenate([np.ones((len(flat), 1)), flat, flat[:, i] * flat[:, j]], axis=1)


class RidgeBaseline:
    """Gama ve nötron için ayrı katsayılar."""

    def __init__(self) -> None:
        self.coefficients: dict[bool, np.ndarray] = {}

    def fit(self, x: np.ndarray, cond: np.ndarray, log_dose: np.ndarray, weight: np.ndarray):
        for neutron in (False, True):
            members = np.flatnonzero((cond[:, 0] > 0.5) == neutron)
            if len(members) == 0:
                continue
            gram, moment = 0.0, 0.0
            for k in members:
                f = features(x[k], cond[k, 1])
                w = weight[k].ravel()
                gram = gram + f.T @ (f * w[:, None])
                moment = moment + f.T @ (w * log_dose[k].ravel())
            penalty = RIDGE * np.trace(gram) / len(gram) * np.eye(len(gram))
            penalty[0, 0] = 0.0
            self.coefficients[neutron] = np.linalg.solve(gram + penalty, moment)
        return self

    def predict(self, x: np.ndarray, cond: np.ndarray) -> np.ndarray:
        """log10 doz, [n,D,H,W]"""
        out = np.empty((len(x), *x.shape[2:]))
        for k in range(len(x)):
            neutron = bool(cond[k, 0] > 0.5)
            if neutron not in self.coefficients:
                raise ValueError("basit model bu parçacık türüyle eğitilmedi")
            out[k] = (features(x[k], cond[k, 1]) @ self.coefficients[neutron]).reshape(x.shape[2:])
        return out
