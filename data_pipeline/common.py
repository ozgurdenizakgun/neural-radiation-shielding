"""Veri hattının ortak sabitleri ve dosya okuma/denetleme işlevleri."""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "data"
SCENARIOS = DATA / "scenarios.json"
XSEC_TABLE = DATA / "xsec_table.h5"
RAW = DATA / "raw"
BUILD = PROJECT / "build"

# --- Izgara: zırh + fantom, [z, y, x] ---
NXY = 16
DXY_MM = 10.0
DZ_MM = 5.0
PHANTOM_SLICES = 40  # 20 cm su
MIN_SHIELD_SLICES = 4  # 2 cm
MAX_SHIELD_SLICES = 30  # 15 cm
DEPTH = 72  # 8'e bölünür; zırhın önü havayla doldurulur

# --- Kaynak: z ekseninde merkezli paralel demet ---
BEAM_RADIUS_MM = 40.0
SOURCE_Z_MM = -100.0

PHOTON_BALANCE_TOLERANCE = 1.0e-3


class BadRun(Exception):
    """Koşu çıktısı eksik ya da fiziksel olarak tutarsız."""


def geant4_environment(build: Path = BUILD) -> dict[str, str]:
    """Geant4 veri yollarını içeren ortam. Conda kurulumunda ortamı kendisi etkinleştirir."""
    if "G4LEDATA" in os.environ:
        return dict(os.environ)
    cache = build / "CMakeCache.txt"
    if not cache.exists():
        raise SystemExit(f"{cache} yok; önce projeyi derleyin (README).")
    for line in cache.read_text().splitlines():
        if line.startswith("Geant4_DIR:"):
            prefix = Path(line.split("=", 1)[1]).parents[2]
            break
    else:
        raise SystemExit("CMakeCache.txt içinde Geant4_DIR bulunamadı.")
    if not (prefix / "conda-meta").is_dir():
        raise SystemExit(f"Önce Geant4 ortamını etkinleştirin: source {prefix}/bin/geant4.sh")
    output = subprocess.run(
        ["micromamba", "run", "-p", str(prefix), "env", "-0"], check=True, capture_output=True
    ).stdout.decode()
    return dict(item.split("=", 1) for item in output.split("\0") if "=" in item)


def load_scenarios(path: Path = SCENARIOS) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"{path} yok; önce generate_scenarios.py çalıştırın.")
    return json.loads(path.read_text())["scenarios"]


class CrossSections:
    """xsectable çıktısı: malzeme başına kütle tesir kesitleri."""

    def __init__(self, path: Path = XSEC_TABLE):
        with h5py.File(path) as f:
            self.names = [m.decode() for m in f["material"][:]]
            self.density = dict(zip(self.names, f["density_g_cm3"][:].astype(float)))
            self.zeff = dict(zip(self.names, f["effective_z"][:].astype(float)))
            self.electrons_per_g = dict(zip(self.names, f["electrons_per_g"][:].astype(float)))
            self.thermal_absorption = dict(
                zip(self.names, f["neutron/thermal_absorption_cm2_g"][:].astype(float))
            )
            self._tables = {
                p: (f[f"{p}/energy_MeV"][:].astype(float), f[f"{p}/total_cm2_g"][:].astype(float))
                for p in ("gamma", "neutron")
            }

    def total(self, particle: str, material: str, energy_mev: float) -> float:
        """Toplam kütle tesir kesiti [cm2/g]."""
        energy, table = self._tables[particle]
        if not energy[0] <= energy_mev <= energy[-1]:
            raise ValueError(f"{energy_mev} MeV tablo aralığının dışında")
        row = np.log(table[self.names.index(material)])
        return float(np.exp(np.interp(np.log(energy_mev), np.log(energy), row)))


@dataclass
class RunResult:
    n_primaries: int
    noise: float  # fantom dozunun gürültü/işaret oranı
    rel_error: float  # dozu > %10 maks. olan fantom voksellerinde ortalama bağıl hata
    wall_time_s: float
    attrs: dict


def phantom_noise(dose: np.ndarray, sem: np.ndarray) -> float:
    """sqrt(sum sem^2 / sum gerçek_doz^2); 1/sqrt(N) ile ölçeklenir.

    E[ortalama^2] = gerçek^2 + sem^2 olduğundan paydadan sem^2 çıkarılır. Böylece az
    istatistikli ön koşudan gerekli parçacık sayısı yanlılık olmadan kestirilebilir.
    """
    variance = float((sem**2).sum())
    signal = float((dose**2).sum()) - variance
    return float("inf") if signal <= 0.0 else float(np.sqrt(variance / signal))


def check_run(h5_path: Path, scenario: dict, n_expected: int) -> RunResult:
    """Koşuyu okur ve denetler; bozuksa BadRun fırlatır."""
    try:
        with h5py.File(h5_path) as f:
            attrs = dict(f.attrs)
            n_shield = int(attrs["n_shield_slices"])
            arrays = {name: f[f"voxels/{name}"][:].astype(float) for name in f["voxels"]}
    except (OSError, KeyError) as error:
        raise BadRun(f"okunamayan HDF5: {error}") from error

    shape = (scenario_slices(scenario) + PHANTOM_SLICES, NXY, NXY)
    if int(attrs["n_primaries"]) != n_expected:
        raise BadRun(f"parçacık sayısı {attrs['n_primaries']:.0f}, beklenen {n_expected}")
    if attrs["source_particle"] != scenario["particle"]:
        raise BadRun(f"kaynak parçacığı {attrs['source_particle']}")
    if abs(attrs["primary_energy_MeV"] / scenario["energy_MeV"] - 1.0) > 1.0e-4:
        raise BadRun(f"kaynak enerjisi {attrs['primary_energy_MeV']} MeV")
    for name, array in arrays.items():
        if array.shape != shape:
            raise BadRun(f"{name} boyutu {array.shape}, beklenen {shape}")
        if not np.isfinite(array).all() or (array < 0.0).any():
            raise BadRun(f"{name} içinde geçersiz değer")
    if scenario["particle"] == "gamma":
        # Nötronda yakalama Q-değerleri yüzünden bu denge kurulmaz, denetlenmez.
        balance = (attrs["deposited_energy_MeV"] + attrs["leaked_energy_MeV"]) / attrs[
            "primary_energy_MeV"
        ]
        if abs(balance - 1.0) > PHOTON_BALANCE_TOLERANCE:
            raise BadRun(f"foton enerji dengesi {balance:.5f}")

    dose, sem = arrays["dose"][n_shield:], arrays["dose_sem"][n_shield:]
    if dose.max() <= 0.0:
        raise BadRun("fantomda doz yok")
    high = dose > 0.1 * dose.max()
    return RunResult(
        n_primaries=n_expected,
        noise=phantom_noise(dose, sem),
        rel_error=float((sem[high] / dose[high]).mean()),
        wall_time_s=float(attrs["wall_time_s"]),
        attrs=attrs,
    )


def scenario_slices(scenario: dict) -> int:
    return sum(layer["slices"] for layer in scenario["layers"])
