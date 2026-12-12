"""3B gamma index (Low ve ark. 1998), global doz normalizasyonu.

gamma(r) = min_r' sqrt( |r - r'|^2 / DTA^2 + (D_değ(r') - D_ref(r))^2 / (p * D_maks)^2 )

Referans Geant4, değerlendirilen modeldir. Yön önemlidir: gürültülü dağılım değerlendirilen
taraf olsaydı, arama şanslı gürültüyü seçer ve geçme oranını yapay olarak yükseltirdi.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

DOSE_PERCENT = 3.0
DISTANCE_MM = 5.0
THRESHOLD = 0.10
SEARCH_STEP_MM = 1.0
MAX_GAMMA = 1.5  # daha büyük değerler bu sınıra kırpılır


def gamma_index(
    reference: np.ndarray,
    evaluated: np.ndarray,
    spacing_mm: tuple[float, float, float],
    max_dose: float | None = None,
    dose_percent: float = DOSE_PERCENT,
    distance_mm: float = DISTANCE_MM,
    threshold: float = THRESHOLD,
) -> np.ndarray:
    """reference ile aynı boyutta gamma; eşiğin altındaki noktalarda NaN.

    Değerlendirilen doz 1 mm adımlarla doğrusal ara değerlenir: 10 mm'lik yanal voksel,
    5 mm'lik mesafe ölçütünden kabadır.
    """
    max_dose = float(reference.max()) if max_dose is None else max_dose
    spacing = np.asarray(spacing_mm, float)
    points = np.argwhere(reference >= threshold * max_dose)
    result = np.full(reference.shape, np.nan)
    if len(points) == 0:
        return result
    target = reference[tuple(points.T)]
    best = np.full(len(points), MAX_GAMMA**2)

    reach = int(np.ceil(MAX_GAMMA * distance_mm / SEARCH_STEP_MM))
    axis = np.arange(-reach, reach + 1) * SEARCH_STEP_MM
    offsets = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    distance2 = (offsets**2).sum(axis=1) / distance_mm**2
    order = np.argsort(distance2, kind="stable")
    for k in order[distance2[order] < MAX_GAMMA**2]:
        active = best > distance2[k]  # uzaklık terimi tek başına bile iyileştiremezse atla
        if not active.any():
            break
        where = (points[active] + offsets[k] / spacing).T
        dose = map_coordinates(evaluated, where, order=1, mode="nearest")
        difference2 = ((dose - target[active]) / (dose_percent / 100.0 * max_dose)) ** 2
        best[active] = np.minimum(best[active], distance2[k] + difference2)
    result[tuple(points.T)] = np.sqrt(best)
    return result


def passing_rate(gamma: np.ndarray) -> float:
    """gamma <= 1 olan noktaların kesri; değerlendirilen nokta yoksa NaN."""
    valid = gamma[np.isfinite(gamma)]
    return float((valid <= 1.0).mean()) if len(valid) else float("nan")
