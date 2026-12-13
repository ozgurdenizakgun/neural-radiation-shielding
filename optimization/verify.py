#!/usr/bin/env python3
"""optimize.py sonucunu Geant4 koşularıyla karşılaştırır -> <klasör>/verification.json

<klasör>/raw altında koşulmuş bütün senaryolar (winner, bare ve varsa references.json
içindekiler) için fantomdaki ortalama dozu modelden ve Geant4'ten verir.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT / d) for d in ("data_pipeline", "models", "evaluation", "optimization")]

import common  # noqa: E402
import optimize  # noqa: E402
import preprocess  # noqa: E402
from predict import Surrogate  # noqa: E402
from run_scenarios import read_status  # noqa: E402
from train import pick_device  # noqa: E402


def phantom_mean(path: Path) -> tuple[float, float]:
    """Fantomun ortalama dozu ve standart hatası.

    D4 katlaması simetrik vokselleri aynı sayı yapar: bağımsız olan, sekizde birlik dilimdeki
    değerlerdir. Derinlikler arası ilinti bilinmediğinden hata tam ilintili varsayılır (üst sınır).
    """
    with h5py.File(path) as f:
        start = int(f.attrs["n_shield_slices"])
        dose = f["voxels/dose"][start:].astype(float)
        sem = f["voxels/dose_sem"][start:].astype(float)
    return float(dose.mean()), float(sem.mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path, help="optimize.py çıktı klasörü")
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--samples", type=int, default=32)
    args = parser.parse_args()

    scenarios = common.load_scenarios(args.directory / "scenarios.json")
    if (args.directory / "references.json").exists():
        scenarios += common.load_scenarios(args.directory / "references.json")
    surrogate, xsec = Surrogate(args.checkpoints, pick_device()), common.CrossSections()
    results = {}
    for scenario in scenarios:
        directory = args.directory / "raw" / scenario["id"]
        status = read_status(directory, scenario)
        if status is None or status["status"] != "done":
            raise SystemExit(f"{directory}: Geant4 koşusu eksik.")
        x = preprocess.build_input(scenario, xsec)[None]
        cond = np.array([[scenario["particle"] == "neutron", np.log10(scenario["energy_MeV"])]])
        log_dose = surrogate.predict(x, cond, args.samples).log_dose[0, preprocess.SHIELD_END:]
        geant4, error = phantom_mean(directory / "run.h5")
        results[scenario["id"]] = {
            "layers": [[la["material"], la["slices"] * optimize.DZ_CM] for la in scenario["layers"]],
            "areal_density_g_cm2": optimize.areal_density(scenario),
            "geant4_dose_Gy": geant4,
            "geant4_sem_upper_Gy": error,
            "unet_dose_Gy": float((10.0 ** log_dose.astype(float)).mean()),
        }
    bare = results["bare"]["geant4_dose_Gy"]
    print(f"{'senaryo':16s} {'g/cm2':>6s} {'Geant4 [Gy]':>12s} {'±en çok':>8s} {'U-Net/Geant4':>13s} {'azaltım':>8s}")
    for name, r in sorted(results.items(), key=lambda item: item[1]["geant4_dose_Gy"]):
        r["reduction_geant4"] = bare / r["geant4_dose_Gy"]
        print(f"{name:16s} {r['areal_density_g_cm2']:6.1f} {r['geant4_dose_Gy']:12.3e} "
              f"%{100 * r['geant4_sem_upper_Gy'] / r['geant4_dose_Gy']:6.1f} "
              f"{r['unet_dose_Gy'] / r['geant4_dose_Gy']:13.2f} {r['reduction_geant4']:7.1f}x")  # fmt: skip
    (args.directory / "verification.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
