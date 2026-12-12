"""Tek bir senaryo için fiziksel karşılaştırma ölçütleri. Dozlar [D,H,W], Gy/birincil."""
from __future__ import annotations

import numpy as np
from gamma_index import gamma_index, passing_rate

MEV_PER_GY_KG = 6.241509074e12


def layer_bounds(slices: list[int], shield_end: int) -> list[tuple[int, int]]:
    """Her zırh katmanının [başlangıç, bitiş) dilimleri, 72'lik ızgarada."""
    start = shield_end - sum(slices)
    edges = start + np.concatenate([[0], np.cumsum(slices)])
    return [(int(a), int(b)) for a, b in zip(edges, edges[1:])]


def phantom_gamma(reference: np.ndarray, evaluated: np.ndarray, shield_end: int, spacing) -> float:
    return passing_rate(gamma_index(reference[shield_end:], evaluated[shield_end:], spacing))


def shield_gamma(reference, evaluated, bounds, spacing) -> float:
    """Katmanlar ayrı ayrı aranır: arayüzün öbür yanından ara değerleme, gerçek doz
    sıçramasını yumuşatıp geçmeyi kolaylaştırırdı. Normalizasyon tüm zırhın en yüksek dozudur."""
    start, end = bounds[0][0], bounds[-1][1]
    maximum = float(reference[start:end].max())
    values = [
        gamma_index(reference[a:b], evaluated[a:b], spacing, max_dose=maximum).ravel()
        for a, b in bounds
    ]
    return passing_rate(np.concatenate(values))


def symmetric_noise(shape: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    """Standart normal gürültü; skorlar D4 katlandığından simetrik vokseller aynı değeri alır."""
    n = shape[-1]
    i = np.minimum(np.arange(n), n - 1 - np.arange(n))
    a, b = np.meshgrid(i, i, indexing="ij")
    return rng.standard_normal(shape)[..., np.minimum(a, b), np.maximum(a, b)]


def noisy_reference(dose: np.ndarray, rel_error: np.ndarray, seed: int) -> np.ndarray:
    """dose doğru kabul edilirse Geant4'ün bu istatistikle vereceği türden bir sonuç."""
    noise = symmetric_noise(dose.shape, np.random.default_rng(seed))
    return np.maximum(dose * (1.0 + rel_error * noise), 0.0)


def log10_error(reference, evaluated, weight) -> float:
    """MC hatasına göre ağırlıklı ortalama |log10(model/Geant4)|."""
    if weight.sum() <= 0:
        return float("nan")
    ratio = np.abs(np.log10(evaluated) - np.log10(np.where(reference > 0, reference, 1.0)))
    return float((ratio * weight).sum() / weight.sum())


def interface_error(reference, evaluated, weight, bounds, shield_end) -> dict[str, float]:
    """Malzeme sınırına komşu dilimlerdeki hata ile kalan dilimlerdeki hata."""
    near = np.zeros(reference.shape[0], bool)
    for _, edge in bounds:
        near[edge - 1 : edge + 1] = True
    scored = np.arange(reference.shape[0]) >= bounds[0][0]
    return {
        name: log10_error(reference[rows], evaluated[rows], weight[rows])
        for name, rows in (("interface", near & scored), ("interior", ~near & scored))
    }


def deposited_energy(dose: np.ndarray, mass_kg: np.ndarray, rows: slice) -> float:
    return float((dose[rows] * mass_kg[rows]).sum() * MEV_PER_GY_KG)


def coverage(reference, evaluated, rel_error, log_std, mask) -> dict[str, float]:
    """|hata| <= k sigma olan voksel kesri; iyi kalibre modelde yaklaşık 0.68 ve 0.95.

    sigma, modelin belirsizliği ile Geant4'ün istatistik hatasının karesel toplamıdır. Bağıl
    hatası %20'yi aşan vokseller dışarıdadır: orada log dozun hatası normal dağılmaz.
    """
    use = mask & (rel_error < 0.2)
    if not use.any():
        return {"1sigma": float("nan"), "2sigma": float("nan")}
    sigma = np.hypot(log_std[use], rel_error[use] / np.log(10.0))
    error = np.abs(np.log10(evaluated[use]) - np.log10(reference[use]))
    return {f"{k}sigma": float((error <= k * sigma).mean()) for k in (1, 2)}


def central_axis(values: np.ndarray) -> np.ndarray:
    """Merkezdeki dört yanal vokselin ortalaması, [D]."""
    middle = values.shape[-1] // 2
    return values[:, middle - 1 : middle + 1, middle - 1 : middle + 1].mean(axis=(1, 2))
